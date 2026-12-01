/* -*- Mode:C++; c-file-style:"gnu"; indent-tabs-mode:nil; -*- */
/*
 * Minimal RDMA-over-Converged-Ethernet simulation with DCQCN.
 *
 * Topology:
 *   serverA (node 0) ── 100G/1µs ── switch (node 2) ── 100G/1µs ── serverB (node 1)
 *
 * One RDMA WRITE flow: serverA → serverB, 10 MB, starting at t=0.
 * Congestion control: DCQCN (cc_mode = 1).
 * PFC is enabled to provide a lossless fabric.
 *
 * Build:
 *   ./ns3 build rdma_simple_packet
 *
 * Run (from the ns-3.39 root):
 *   mkdir -p data_out
 *   ./ns3 run examples/rdma_small/rdma_simple_packet
 *
 * Output:
 *   data_out/fct-simple.txt  – per-flow completion time record
 */

#include <iostream>
#include <map>
#include <vector>
#include "ns3/core-module.h"
#include "ns3/qbb-helper.h"
#include "ns3/applications-module.h"
#include "ns3/internet-module.h"
#include "ns3/global-route-manager.h"
#include "ns3/ipv4-static-routing-helper.h"
#include "ns3/packet.h"
#include <ns3/rdma.h>
#include <ns3/rdma-client.h>
#include <ns3/rdma-client-helper.h>
#include <ns3/rdma-driver.h>
#include <ns3/rdma-hw.h>
#include <ns3/switch-node.h>
#include "ns3/qbb-header.h"

using namespace ns3;
using namespace std;

NS_LOG_COMPONENT_DEFINE("RDMA_SIMPLE");

// ---------------------------------------------------------------------------
// Simulation parameters – tweak here or extend with CommandLine as needed
// ---------------------------------------------------------------------------
const uint32_t CC_MODE         = 1;          // 1 = DCQCN
const uint32_t PACKET_PAYLOAD  = 4096;        // bytes per RDMA packet
const double   PAUSE_TIME      = 5;           // PFC pause quantum (µs)
const double   SIM_STOP_S      = 0.05;        // simulation stop time (s)
const uint64_t FLOW_SIZE_BYTES = 100000000;    // 100 MB RDMA WRITE

// DCQCN knobs (same defaults as HPCC / PowerTCP code-base)
const double   ALPHA_RESUME    = 55;
const double   RP_TIMER        = 20;         // µs
const double   EWMA_GAIN       = 1.0 / 16;
const uint32_t FAST_RECOV      = 5;
const double   RATE_DEC_INTV   = 4;

// ECN thresholds for 100 Gbps links
const uint32_t KMIN_100G       = 50;         // KB
const uint32_t KMAX_100G       = 250;        // KB
const double   PMAX_100G       = 0.5;
const uint32_t SWITCH_BUF_MB   = 20;

// Output files
std::string BASE_DIR;
std::string FCT_FILE;
std::string PCAP_PREFIX;
std::string DCQCN_LOG_FILE;
std::string QUEUE_LOG_FILE;
std::string PACKET_LOG_FILE;
std::string scenario_name = "SIMPLE";
const uint64_t    DCQCN_SAMPLE_NS = 5000;
const uint64_t    QUEUE_SAMPLE_NS = 500;               // sampling period (5 µs)

// ---------------------------------------------------------------------------
// Global state (mirrors the original HPCC/PowerTCP simulation structure)
// ---------------------------------------------------------------------------
NodeContainer n;  // n[0]=serverA, n[1]=serverB, n[2]=switch
std::vector<Ipv4Address> serverAddress;

struct Interface {
    uint32_t idx;
    bool     up;
    uint64_t delay;  // ns
    uint64_t bw;     // bps
    Interface() : idx(0), up(false), delay(0), bw(0) {}
};

map<Ptr<Node>, map<Ptr<Node>, Interface>>            nbr2if;
map<Ptr<Node>, map<Ptr<Node>, vector<Ptr<Node>>>>    nextHop;
map<Ptr<Node>, map<Ptr<Node>, uint64_t>>             pairDelay;
map<Ptr<Node>, map<Ptr<Node>, uint64_t>>             pairTxDelay;
map<uint32_t,  map<uint32_t,  uint64_t>>             pairBw;
map<Ptr<Node>, map<Ptr<Node>, uint64_t>>             pairBdp;
map<uint32_t,  map<uint32_t,  uint64_t>>             pairRtt;

uint64_t maxRtt = 0, maxBdp = 0;
FILE    *dcqcn_log = nullptr;
FILE    *packet_log = nullptr;
FILE    *qlen_output  = nullptr;

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------
Ipv4Address node_id_to_ip(uint32_t id)
{
    return Ipv4Address(0x0b000001u
                       + ((id / 256) * 0x00010000u)
                       + ((id % 256) * 0x00000100u));
}

uint32_t ip_to_node_id(Ipv4Address ip)
{
    return (ip.Get() >> 8) & 0xffffu;
}

void qp_finish(FILE *fout, Ptr<RdmaQueuePair> q)
{
    uint32_t sid = ip_to_node_id(q->sip);
    uint32_t did = ip_to_node_id(q->dip);
    uint64_t base_rtt = pairRtt[sid][did];
    uint64_t b        = pairBw[sid][did];

    uint32_t total_bytes =
        q->m_size
        + ((q->m_size - 1) / PACKET_PAYLOAD + 1)
          * (CustomHeader::GetStaticWholeHeaderSize() - IntHeader::GetStaticSize());

    uint64_t standalone_fct = base_rtt + total_bytes * 8000000000lu / b;

    // sip dip sport dport size(B) start_time(ns) fct(ns) standalone_fct(ns)
    fprintf(fout, "%08x %08x %u %u %lu %lu %lu %lu\n",
            q->sip.Get(), q->dip.Get(),
            q->sport, q->dport,
            q->m_size,
            q->startTime.GetTimeStep(),
            (Simulator::Now() - q->startTime).GetTimeStep(),
            standalone_fct);
    fflush(fout);

    Ptr<RdmaDriver> rdma = n.Get(did)->GetObject<RdmaDriver>();
    rdma->m_rdma->DeleteRxQp(q->sip.Get(), q->m_pg, q->sport);
}

// ---------------------------------------------------------------------------
// Routing (copied verbatim from powertcp-evaluation-burst.cc)
// ---------------------------------------------------------------------------
void CalculateRoute(Ptr<Node> host)
{
    vector<Ptr<Node>> q;
    map<Ptr<Node>, int>      dis;
    map<Ptr<Node>, uint64_t> delay, txDelay, bw;

    q.push_back(host);
    dis[host] = 0; delay[host] = 0; txDelay[host] = 0;
    bw[host] = 0xfffffffffffffffflu;

    for (int i = 0; i < (int)q.size(); i++) {
        Ptr<Node> now = q[i];
        int d = dis[now];
        for (auto &kv : nbr2if[now]) {
            if (!kv.second.up) continue;
            Ptr<Node> next = kv.first;
            if (dis.find(next) == dis.end()) {
                dis[next]     = d + 1;
                delay[next]   = delay[now]   + kv.second.delay;
                txDelay[next] = txDelay[now] + PACKET_PAYLOAD * 1000000000lu * 8 / kv.second.bw;
                bw[next]      = min(bw[now], kv.second.bw);
                if (next->GetNodeType()) q.push_back(next);
            }
            if (d + 1 == dis[next])
                nextHop[next][host].push_back(now);
        }
    }
    for (auto &kv : delay)   pairDelay[kv.first][host]   = kv.second;
    for (auto &kv : txDelay) pairTxDelay[kv.first][host] = kv.second;
    for (auto &kv : bw)      pairBw[kv.first->GetId()][host->GetId()] = kv.second;
}

void CalculateRoutes()
{
    for (uint32_t i = 0; i < n.GetN(); i++)
        if (n.Get(i)->GetNodeType() == 0)
            CalculateRoute(n.Get(i));
}

void SetRoutingEntries()
{
    for (auto &i : nextHop) {
        Ptr<Node> node = i.first;
        for (auto &j : i.second) {
            Ptr<Node>   dst     = j.first;
            Ipv4Address dstAddr = dst->GetObject<Ipv4>()->GetAddress(1, 0).GetLocal();
            for (auto &next : j.second) {
                uint32_t iface = nbr2if[node][next].idx;
                if (node->GetNodeType())
                    DynamicCast<SwitchNode>(node)->AddTableEntry(dstAddr, iface);
                else
                    node->GetObject<RdmaDriver>()->m_rdma->AddTableEntry(dstAddr, iface);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Periodic DCQCN sender-state logger
//
// Samples the single sender QP every DCQCN_SAMPLE_NS nanoseconds and appends
// one CSV row to dcqcn_log:
//   time_ns          – simulation time (ns)
//   rate_bps         – current sending rate (bps)
//   target_rate_bps  – DCQCN target rate (bps)
//   alpha            – DCQCN alpha (congestion estimate, 0–1)
//   rp_stage         – rate-increase stage (0=fast-recovery, 1..N=active/hyper increase)
//   decrease_cnp     – 1 if a CNP arrived since the last rate-decrease check
//   alpha_cnp        – 1 if a CNP arrived in the current alpha-update slot
// ---------------------------------------------------------------------------
void LogDcqcnState()
{
    Ptr<RdmaDriver>    rdmaA = n.Get(0)->GetObject<RdmaDriver>();
    // Identify the QP by (dip, sport, pg) — same values used in RdmaClientHelper.
    Ptr<RdmaQueuePair> qp    = rdmaA->m_rdma->GetQp(serverAddress[1].Get(), 10000, 3);
    if (qp == nullptr) return;  // QP was removed after flow completion

    fprintf(dcqcn_log,
            "%lu,%lu,%lu,%.6f,%u,%d,%d\n",
            Simulator::Now().GetNanoSeconds(),
            qp->m_rate.GetBitRate(),
            qp->mlx.m_targetRate.GetBitRate(),
            qp->mlx.m_alpha,
            qp->mlx.m_rpTimeStage,
            (int)qp->mlx.m_decrease_cnp_arrived,
            (int)qp->mlx.m_alpha_cnp_arrived);
    fflush(dcqcn_log);

    if (!qp->IsFinished())
        Simulator::Schedule(NanoSeconds(DCQCN_SAMPLE_NS), LogDcqcnState);
}


void LogPacketEvent(Ptr<RdmaQueuePair> qp, CustomHeader &ch, const std::string& event_type)
{
    if (!packet_log) return;
    
    uint32_t sender_id = ip_to_node_id(qp->sip);
    uint32_t receiver_id = ip_to_node_id(qp->dip);

    uint8_t cnp = (ch.ack.flags >> qbbHeader::FLAG_CNP) & 1;
    if(cnp != 0 && cnp != 1){
        printf("cnp %u", cnp);
    }
    uint64_t curr_time = Simulator::Now().GetNanoSeconds();
    uint64_t ack_delta = qp->timing.ack_delta;
    uint64_t tx_delta = qp->timing.tx_delta;
    uint64_t rtt = qp->timing.curr_Rtt;
    fprintf(packet_log,
            "%lu,%u,%u,%lu,%s,%u,%lu,%lu,%lu,%lu,%u,%.6f,%lu\n",
            curr_time,
            sender_id,
            receiver_id,
            qp->flowId,
            event_type.c_str(),
            cnp,
            ack_delta,
            tx_delta,
            rtt,
            qp->m_rate.GetBitRate(),
            qp->lastPktSize,  // packet size
            qp->mlx.m_alpha,
            qp->m_size
    );
    fflush(packet_log);
}
void LogPacketEventRec(Ptr<RdmaRxQueuePair> qp, CustomHeader &ch, const std::string& event_type)
{
    if (!packet_log) return;
    
    uint32_t sender_id = (qp->sip >> 8) & 0xffffu;
    uint32_t receiver_id = (qp->dip >> 8) & 0xffffu;
    uint8_t ecnbits = ch.GetIpv4EcnBits();
    
    fprintf(packet_log,
            "%lu,%u,%u,%lu,%s,%u,%lu,%lu,%lu,%lu,%u,%.6f,%lu\n",
            Simulator::Now().GetNanoSeconds(),
            sender_id,
            receiver_id,
            qp->flowId,
            event_type.c_str(),
            ecnbits,
            0,
            0,
            0,
            0,
            0,  // packet size
            0.0,
            0);
    fflush(packet_log);
}
void monitor_buffer(NodeContainer *n) {
    uint64_t now = Simulator::Now().GetNanoSeconds();

    for (uint32_t i = 0; i < n->GetN(); i++) {
        if (n->Get(i)->GetNodeType() == 1) {   // switch
            Ptr<SwitchNode> sw = DynamicCast<SwitchNode>(n->Get(i));

            for (uint32_t j = 0; j < sw->GetNDevices(); j++) {

                uint32_t total_bytes = 0;

                for (uint32_t k = 0; k < SwitchMmu::qCnt; k++) {
                    total_bytes += sw->m_mmu->egress_bytes[j][k];
                }

                fprintf(qlen_output,
                        "%lu,%u,%u,%u\n",
                        now,
                        i,          // switch id
                        j,          // port id
                        total_bytes // queue occupancy bytes
                );
            }
        }
    }

    fflush(qlen_output);

    Simulator::Schedule(NanoSeconds(QUEUE_SAMPLE_NS), &monitor_buffer, n);
}
// ---------------------------------------------------------------------------
// Main
// ---------------------------------------------------------------------------
int main(int argc, char *argv[])
{
    // -----------------------------------------------------------------------
    // Output directory setup
    // -----------------------------------------------------------------------

    // map cc_mode → string
    std::string cc_mode_name;
    if (CC_MODE == 1) {
        cc_mode_name = "dcqcn";
    } else if (CC_MODE == 11) {
        cc_mode_name = "ml";
    } else {
        cc_mode_name = "mode_" + std::to_string(CC_MODE);
    }

    // build directory path
    BASE_DIR = "data_out/" + scenario_name + "/" + cc_mode_name;

    // create directories
    std::string cmd = "mkdir -p " + BASE_DIR;
    system(cmd.c_str());

    // define file paths
    FCT_FILE        = BASE_DIR + "/fct-simple.txt";
    PCAP_PREFIX     = BASE_DIR + "/rdma-simple";
    DCQCN_LOG_FILE  = BASE_DIR + "/dcqcn-state.csv";
    QUEUE_LOG_FILE  = BASE_DIR + "/queue-simple.csv";
    PACKET_LOG_FILE = BASE_DIR + "/rdma-packets.csv";
    // -----------------------------------------------------------------------
    // 1. CC-mode global config
    // -----------------------------------------------------------------------
    // DCQCN uses no INT header, so set mode to NONE.
    IntHeader::mode = IntHeader::NONE;

    Config::SetDefault("ns3::QbbNetDevice::PauseTime",  UintegerValue(PAUSE_TIME));
    Config::SetDefault("ns3::QbbNetDevice::QcnEnabled", BooleanValue(true));

    // -----------------------------------------------------------------------
    // 2. Create nodes
    //    Index 0 = serverA (sender), 1 = serverB (receiver), 2 = switch
    // -----------------------------------------------------------------------
    Ptr<Node>       serverA = CreateObject<Node>();
    Ptr<Node>       serverB = CreateObject<Node>();
    Ptr<SwitchNode> sw      = CreateObject<SwitchNode>();

    sw->SetAttribute("EcnEnabled", BooleanValue(true));
    sw->SetNodeType(1);   // 1 = ToR switch

    n.Add(serverA);
    n.Add(serverB);
    n.Add(sw);

    InternetStackHelper internet;
    Ipv4GlobalRoutingHelper globalRoutingHelper;
    internet.SetRoutingHelper(globalRoutingHelper);
    internet.Install(n);

    // Pre-assign server IPs (before link installation, so they become the
    // primary addresses used by the RDMA stack).
    serverAddress.resize(2);
    serverAddress[0] = node_id_to_ip(0);
    serverAddress[1] = node_id_to_ip(1);

    // -----------------------------------------------------------------------
    // 3. Install 100G links
    // -----------------------------------------------------------------------
    QbbHelper qbb;
    qbb.SetDeviceAttribute("DataRate",   StringValue("100Gbps"));
    qbb.SetChannelAttribute("Delay",     StringValue("1us"));

    Ipv4AddressHelper ipv4Hlp;

    // Link A: serverA ── switch
    NetDeviceContainer dA = qbb.Install(serverA, sw);
    {
        Ptr<Ipv4> ip = serverA->GetObject<Ipv4>();
        ip->AddInterface(dA.Get(0));
        ip->AddAddress(1, Ipv4InterfaceAddress(serverAddress[0], Ipv4Mask(0xff000000)));
    }
    ipv4Hlp.SetBase("10.1.1.0", "255.255.255.0");
    ipv4Hlp.Assign(dA);

    // Link B: serverB ── switch
    NetDeviceContainer dB = qbb.Install(serverB, sw);
    {
        Ptr<Ipv4> ip = serverB->GetObject<Ipv4>();
        ip->AddInterface(dB.Get(0));
        ip->AddAddress(1, Ipv4InterfaceAddress(serverAddress[1], Ipv4Mask(0xff000000)));
    }
    ipv4Hlp.SetBase("10.1.2.0", "255.255.255.0");
    ipv4Hlp.Assign(dB);

    // -----------------------------------------------------------------------
    // 4. Populate nbr2if (needed by routing and BDP computation)
    // -----------------------------------------------------------------------
    auto registerLink = [&](NetDeviceContainer &d, Ptr<Node> a, Ptr<Node> b) {
        Ptr<QbbNetDevice> devA = DynamicCast<QbbNetDevice>(d.Get(0));
        Ptr<QbbNetDevice> devB = DynamicCast<QbbNetDevice>(d.Get(1));
        uint64_t delay_ns =
            DynamicCast<QbbChannel>(devA->GetChannel())->GetDelay().GetTimeStep();

        Interface ifA, ifB;
        ifA.idx = devA->GetIfIndex(); ifA.up = true;
        ifA.delay = delay_ns;         ifA.bw  = devA->GetDataRate().GetBitRate();
        ifB.idx = devB->GetIfIndex(); ifB.up = true;
        ifB.delay = delay_ns;         ifB.bw  = devB->GetDataRate().GetBitRate();

        nbr2if[a][b] = ifA;
        nbr2if[b][a] = ifB;
    };

    registerLink(dA, serverA, sw);
    registerLink(dB, serverB, sw);

    // -----------------------------------------------------------------------
    // 5. Configure switch MMU (Dynamic Thresholds + ECN)
    // -----------------------------------------------------------------------
    {
        Ptr<QbbNetDevice> refDev = DynamicCast<QbbNetDevice>(dA.Get(0));
        uint64_t link_bps    = refDev->GetDataRate().GetBitRate();
        uint64_t link_dly_ns =
            DynamicCast<QbbChannel>(refDev->GetChannel())->GetDelay().GetTimeStep();

        sw->m_mmu->SetAlphaIngress(1.0 / 8);
        sw->m_mmu->SetAlphaEgress(UINT16_MAX);

        uint64_t totalHeadroom = 0;
        for (uint32_t j = 1; j < sw->GetNDevices(); j++) {
            for (uint32_t qu = 0; qu < 8; qu++) {
                sw->m_mmu->ConfigEcn(j, KMIN_100G, KMAX_100G, PMAX_100G);
                uint32_t headroom = (uint32_t)(link_bps * link_dly_ns / 8 / 1000000000) * 3;
                sw->m_mmu->SetHeadroom(headroom, j, qu);
                totalHeadroom += headroom;
            }
        }
        uint64_t pool = (uint64_t)SWITCH_BUF_MB * 1024 * 1024;
        sw->m_mmu->SetBufferPool(pool + totalHeadroom);
        sw->m_mmu->SetIngressPool(pool);
        sw->m_mmu->SetEgressLosslessPool(pool);
        sw->m_mmu->node_id = sw->GetId();
    }

    // -----------------------------------------------------------------------
    // 6. Install RDMA driver on servers
    // -----------------------------------------------------------------------
#if ENABLE_QP
    FILE *fct_output = fopen(FCT_FILE.c_str(), "w");
    NS_ASSERT_MSG(fct_output, "Could not open " << FCT_FILE
                  << " – make sure the 'data_out/' directory exists.");

    // Open packet log
    packet_log = fopen(PACKET_LOG_FILE.c_str(), "w");
    NS_ASSERT_MSG(packet_log, "Could not open data_out/rdma-packets.csv");
    fprintf(packet_log,
            "time_ns,sender_id,receiver_id,flow_num,event,ecn,ack_delta,tx_delta,curr_rtt,rate_bps,pkt_size,alpha,flow_size\n");
    fflush(packet_log);

    auto installRdma = [&](Ptr<Node> node) {
        Ptr<RdmaHw> rdmaHw = CreateObject<RdmaHw>();
        rdmaHw->SetAttribute("ClampTargetRate",      BooleanValue(false));
        rdmaHw->SetAttribute("AlphaResumInterval",   DoubleValue(ALPHA_RESUME));
        rdmaHw->SetAttribute("RPTimer",              DoubleValue(RP_TIMER));
        rdmaHw->SetAttribute("FastRecoveryTimes",    UintegerValue(FAST_RECOV));
        rdmaHw->SetAttribute("EwmaGain",             DoubleValue(EWMA_GAIN));
        rdmaHw->SetAttribute("RateAI",               DataRateValue(DataRate("40Mb/s")));
        rdmaHw->SetAttribute("RateHAI",              DataRateValue(DataRate("100Mb/s")));
        rdmaHw->SetAttribute("L2BackToZero",         BooleanValue(false));
        rdmaHw->SetAttribute("L2ChunkSize",          UintegerValue(4000));
        rdmaHw->SetAttribute("L2AckInterval",        UintegerValue(1));
        rdmaHw->SetAttribute("CcMode",               UintegerValue(CC_MODE));
        rdmaHw->SetAttribute("RateDecreaseInterval", DoubleValue(RATE_DEC_INTV));
        rdmaHw->SetAttribute("MinRate",              DataRateValue(DataRate("100Mb/s")));
        rdmaHw->SetAttribute("Mtu",                  UintegerValue(PACKET_PAYLOAD));
        rdmaHw->SetAttribute("MiThresh",             UintegerValue(5));
        rdmaHw->SetAttribute("VarWin",               BooleanValue(false));
        rdmaHw->SetAttribute("FastReact",            BooleanValue(true));
        rdmaHw->SetAttribute("MultiRate",            BooleanValue(false));
        rdmaHw->SetAttribute("SampleFeedback",       BooleanValue(false));
        rdmaHw->SetAttribute("TargetUtil",           DoubleValue(0.98));
        rdmaHw->SetAttribute("RateBound",            BooleanValue(true));
        rdmaHw->SetAttribute("DctcpRateAI",          DataRateValue(DataRate("1000Mb/s")));
        // PowerTCP/Theta-PowerTCP are disabled; this is pure DCQCN.
        rdmaHw->SetAttribute("PowerTCPEnabled",      BooleanValue(false));
        rdmaHw->SetAttribute("PowerTCPdelay",        BooleanValue(false));
        rdmaHw->SetPintSmplThresh(1.0);

        Ptr<RdmaDriver> rdma = CreateObject<RdmaDriver>();
        rdma->SetNode(node);
        rdma->SetRdmaHw(rdmaHw);
        node->AggregateObject(rdma);
        rdma->Init();
        rdma->TraceConnectWithoutContext("QpComplete",
                                         MakeBoundCallback(qp_finish, fct_output));
        // NEW: Connect packet event trace
        rdma->m_rdma->TraceConnectWithoutContext("PacketEvent",
                                                 MakeBoundCallback(LogPacketEvent));
    };

    installRdma(serverA);
    installRdma(serverB);
#endif

    // ACKs go in low-priority queue 3
    RdmaEgressQueue::ack_q_idx = 3;

    // -----------------------------------------------------------------------
    // 7. Routing
    // -----------------------------------------------------------------------
    CalculateRoutes();
    SetRoutingEntries();

    // -----------------------------------------------------------------------
    // 8. Compute BDP / RTT for the single server pair
    // -----------------------------------------------------------------------
    for (uint32_t i = 0; i < 2; i++) {
        for (uint32_t j = 0; j < 2; j++) {
            if (i == j) continue;
            uint64_t delay   = pairDelay[n.Get(i)][n.Get(j)];
            uint64_t txDelay = pairTxDelay[n.Get(i)][n.Get(j)];
            uint64_t rtt     = delay * 2 + txDelay;
            uint64_t bw      = pairBw[i][j];
            uint64_t bdp     = rtt * bw / 1000000000 / 8;
            pairBdp[n.Get(i)][n.Get(j)] = bdp;
            pairRtt[i][j] = rtt;
            if (bdp > maxBdp) maxBdp = bdp;
            if (rtt > maxRtt) maxRtt = rtt;
        }
    }
    printf("maxRtt=%lu ns   maxBdp=%lu bytes\n", maxRtt, maxBdp);

    // -----------------------------------------------------------------------
    // 9. Configure switch CC
    // -----------------------------------------------------------------------
    sw->SetAttribute("CcMode",       UintegerValue(CC_MODE));
    sw->SetAttribute("MaxRtt",       UintegerValue(maxRtt));
    sw->SetAttribute("PowerEnabled", BooleanValue(false));

    Ipv4GlobalRoutingHelper::PopulateRoutingTables();

    // -----------------------------------------------------------------------
    // 10. Install the single RDMA WRITE flow: serverA → serverB
    // -----------------------------------------------------------------------
#if ENABLE_QP
    RdmaClientHelper clientHelper(
        3,                // priority group (RDMA uses PG 3)
        serverAddress[0], serverAddress[1],
        10000,            // source port
        10000,            // destination port
        FLOW_SIZE_BYTES,  // bytes to write
        maxBdp,           // window = BDP (bytes)
        maxRtt,           // base RTT (ns)
        Simulator::GetMaximumSimulationTime()
    );
    ApplicationContainer app = clientHelper.Install(serverA);
    app.Start(Seconds(0.0));
#endif

    // -----------------------------------------------------------------------
    // 11. Enable pcap on the switch ports only.
    //
    // QbbNetDevice::Receive() for server (host) nodes dispatches RDMA packets
    // (ip.proto 0x11/0xFC/0xFD/0xFE/0xFF) directly to m_rdmaReceiveCb without
    // firing m_promiscSnifferTrace, so server-NIC pcap files would be empty.
    // On the TX side, RDMA queue-pair dequeues (DequeueAndTransmit) also call
    // TransmitStart directly, again bypassing the sniffer.
    //
    // Switch ports DO fire m_promiscSnifferTrace (line ~387 of qbb-net-device.cc)
    // in DequeueAndTransmit, capturing every packet the switch transmits:
    //   data_out/rdma-simple-2-1.pcap  switch → serverA  (ACKs, CNPs, PFC)
    //   data_out/rdma-simple-2-2.pcap  switch → serverB  (RDMA data)
    // -----------------------------------------------------------------------
    //qbb.EnablePcap(PCAP_PREFIX, dA.Get(1), false);   // switch port → serverA
    //qbb.EnablePcap(PCAP_PREFIX, dB.Get(1), false);   // switch port → serverB

    // -----------------------------------------------------------------------
    // 12. DCQCN congestion-state logger
    // -----------------------------------------------------------------------
#if ENABLE_QP
    dcqcn_log = fopen(DCQCN_LOG_FILE.c_str(), "w");
    NS_ASSERT_MSG(dcqcn_log, "Could not open " << DCQCN_LOG_FILE
                  << " – make sure the 'data_out/' directory exists.");
    fprintf(dcqcn_log,
            "time_ns,rate_bps,target_rate_bps,alpha,rp_stage,decrease_cnp,alpha_cnp\n");
    // First sample after one interval so the QP is guaranteed to be in m_qpMap.
    Simulator::Schedule(NanoSeconds(DCQCN_SAMPLE_NS), LogDcqcnState);
    qlen_output = fopen(QUEUE_LOG_FILE.c_str(), "w");
    NS_ASSERT_MSG(qlen_output, "Could not open " << QUEUE_LOG_FILE
                  << " – make sure the 'data_out/' directory exists.");
    fprintf(qlen_output,
            "time_ns,switch_id,port_id,queue_occupancy\n");
    Simulator::Schedule(NanoSeconds(QUEUE_SAMPLE_NS), &monitor_buffer, &n);
#endif

    cout << "\nTopology : serverA ── 100G/1µs ── switch ── 100G/1µs ── serverB\n";
    cout << "CC mode  : DCQCN (cc_mode=" << CC_MODE << ")\n";
    cout << "Flow     : RDMA WRITE " << FLOW_SIZE_BYTES / 1e6 << " MB, serverA → serverB\n";
    cout << "Stop at  : " << SIM_STOP_S << " s\n";
    cout << "PCAP     : " << PCAP_PREFIX << "-2-1.pcap (ACKs/CNPs) | "
         << PCAP_PREFIX << "-2-2.pcap (data)\n";
    cout << "CC log   : " << DCQCN_LOG_FILE << " (sampled every "
         << DCQCN_SAMPLE_NS << " ns)\n\n";

    Simulator::Stop(Seconds(SIM_STOP_S));
    Simulator::Run();
    Simulator::Destroy();

    if (dcqcn_log) fclose(dcqcn_log);
    if (packet_log) fclose(packet_log);  // NEW: Close packet log
    if (qlen_output) fclose(qlen_output);
    cout << "\nDone. FCT results: " << FCT_FILE
         << "\n     CC log:       " << DCQCN_LOG_FILE
         << "\n     Packet log:   data_out/rdma-packets.csv\n";
    return 0;
}

/* -*- Mode:C++; c-file-style:"gnu"; indent-tabs-mode:nil; -*- */
/*
 * Elephant & Mice flows simulation – data_out of large long-lived and small 
 * short-lived flows.
 *
 * Topology:
 *
 *   elephant0 ─┐
 *   elephant1 ─┤
 *   mouse0   ──┤
 *   mouse1   ──┼── switch ─── receiver
 *   mouse2   ──┤
 *   mouse3   ──┤
 *   ...      ──┘
 *
 * Elephant flows: A few long-lived flows, each sending ELEPHANT_SIZE_BYTES
 * Mice flows: Many short-lived flows arriving in waves every MICE_ARRIVAL_INTERVAL
 *
 * Build:
 *   ./ns3 build rdma_elephant_mice
 *
 * Run (from the ns-3.39 root):
 *   mkdir -p data_out
 *   ./ns3 run examples/rdma_cc/rdma_elephant_mice
 *
 * Outputs:
 *   data_out/fct-elephant-mice.txt      – one line per completed flow
 *   data_out/dcqcn-elephant-mice.csv    – per-flow DCQCN state over time
 *   data_out/rdma-elephant-mice-<n>-<d>.pcap
 */

#include <iostream>
#include <map>
#include <sstream>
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

NS_LOG_COMPONENT_DEFINE("RDMA_ELEPHANT_MICE");
#define STAGGERED

// ---------------------------------------------------------------------------
// Simulation parameters – tweak here
// ---------------------------------------------------------------------------
const uint32_t CC_MODE              = 1;          // 1 = DCQCN
const uint32_t N_ELEPHANT_FLOWS     = 4;          // number of large long-lived flows
const uint32_t N_MICE_FLOWS         = 5;          // number of small flows per wave
const uint32_t N_MICE_WAVES         = 4;          // number of mice waves
const uint32_t PACKET_PAYLOAD       = 4096;       // bytes per RDMA packet 
const double   PAUSE_TIME           = 5;          // PFC pause quantum (µs)
const double   SIM_STOP_S           = 0.1;        // simulation duration (s)
const uint64_t ELEPHANT_SIZE_BYTES  = 100000000;  
const uint64_t MICE_SIZE_BYTES      = 5000000;    // 5 MB per mouse (short-lived)
const double   MICE_ARRIVAL_INTERVAL = 0.004;      // mice arrival interval (s)

// DCQCN knobs
const double   ALPHA_RESUME    = 55;
const double   RP_TIMER        = 20;         // µs
const double   EWMA_GAIN       = 1.0 / 16;
const uint32_t FAST_RECOV      = 5;
const double   RATE_DEC_INTV   = 4;

// ECN thresholds for 100 Gbps links
const uint32_t KMIN_100G       = 50;         // KB
const uint32_t KMAX_100G       = 250;       // KB
const double   PMAX_100G       = 0.5;
const uint32_t SWITCH_BUF_MB   = 20;        // large buffer → no loss, pure DCQCN

// Output files
// -----------------------------------------------------------------------
// Output directory setup
// -----------------------------------------------------------------------
std::string BASE_DIR;
std::string FCT_FILE;
std::string PCAP_PREFIX;
std::string DCQCN_LOG_FILE;
std::string QUEUE_LOG_FILE;
std::string PACKET_LOG_FILE;
std::string scenario_name = "ELEPHANT_MICE";
const uint64_t    DCQCN_SAMPLE_NS = 5000;   // sample every 5 µs
const uint64_t    QUEUE_SAMPLE_NS = 500;     // sample every 0.5 µs

// ---------------------------------------------------------------------------
// Global state
// ---------------------------------------------------------------------------
// Node layout: 
//   n[0..N_ELEPHANT_FLOWS-1]           = elephant senders
//   n[N_ELEPHANT_FLOWS..N_ELEPHANT_FLOWS+N_MICE_FLOWS-1] = mice senders
//   n[N_ELEPHANT_FLOWS+N_MICE_FLOWS]   = receiver
//   n[N_ELEPHANT_FLOWS+N_MICE_FLOWS+1] = switch
NodeContainer n;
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
FILE    *dcqcn_log  = nullptr;
FILE    *fct_output = nullptr;
FILE    *packet_log  = nullptr;
FILE    *qlen_output  = nullptr;

uint32_t total_nodes = N_ELEPHANT_FLOWS + N_MICE_FLOWS + 2; // receiver + switch
uint32_t receiver_id = N_ELEPHANT_FLOWS + N_MICE_FLOWS;
uint32_t switch_id   = N_ELEPHANT_FLOWS + N_MICE_FLOWS + 1;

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

    fprintf(fout, "%08x %08x %u %u %lu %lu %lu %lu\n",
            q->sip.Get(), q->dip.Get(),
            q->sport, q->dport,
            q->m_size,
            q->startTime.GetTimeStep(),
            (Simulator::Now() - q->startTime).GetTimeStep(),
            standalone_fct);
    fflush(fout);

    // Clean up the receiver-side RX QP.
    Ptr<RdmaDriver> rdma = n.Get(did)->GetObject<RdmaDriver>();
    rdma->m_rdma->DeleteRxQp(q->sip.Get(), q->m_pg, q->sport);
}

// ---------------------------------------------------------------------------
// Routing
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
// Periodic DCQCN state logger – samples all active flows each interval.
//
// CSV columns:
//   sender_id        – which sender
//   receiver_id      – receiver
//   time_ns          – simulation time (ns)
//   rate_bps         – current sending rate (bps)
//   target_rate_bps  – DCQCN target rate (bps)
//   alpha            – congestion estimate α ∈ [0,1]
//   rp_stage         – rate-increase stage
// ---------------------------------------------------------------------------
void LogDcqcnState()
{
    // Every active QP of every host, read from its RdmaHw (no reconstruction of QP keys from ports, which
    // vary per flow, wave or burst in this scenario). flow_num matches the packet log.
    for (uint32_t node = 0; node < n.GetN(); node++) {
        Ptr<RdmaDriver> rdma = n.Get(node)->GetObject<RdmaDriver>();
        if (rdma == nullptr) continue; // switch
        for (const auto& entry : rdma->m_rdma->m_qpMap) {
            Ptr<RdmaQueuePair> qp = entry.second;
            if (qp == nullptr || qp->IsFinished()) continue;
            fprintf(dcqcn_log, "%u,%u,%lu,%lu,%lu,%.6f,%u,%lu\n",
                    node,
                    ip_to_node_id(qp->dip),
                    Simulator::Now().GetNanoSeconds(),
                    qp->m_rate.GetBitRate(),
                    qp->mlx.m_targetRate.GetBitRate(),
                    qp->mlx.m_alpha,
                    qp->mlx.m_rpTimeStage,
                    qp->flowId);
        }
    }
    fflush(dcqcn_log);

    // Schedule next logging event
    Simulator::Schedule(NanoSeconds(DCQCN_SAMPLE_NS), LogDcqcnState);
}

// Add packet event callback function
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
            0,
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
// Flow scheduling
// ---------------------------------------------------------------------------
void ScheduleMiceWave(uint32_t wave_num)
{
    if (wave_num >= N_MICE_WAVES) return;
    double stag = 0.0;

    for (uint32_t i = 0; i < N_MICE_FLOWS; i++) {
        uint32_t src = N_ELEPHANT_FLOWS + i;
        uint16_t sport = 10000 + N_ELEPHANT_FLOWS + i + wave_num;
        uint16_t dport = 10000 + wave_num;
        #ifdef STAGGERED
        //train:
        //if ((wave_num %2) && (i  > 0)){
        //    stag += 0.002;
        //}
        if ((wave_num %2) && (i  > 0)){
            stag += 0.001;
            if (i%2){
               stag += 0.002; 
            }
        }
        #endif

        
        RdmaClientHelper clientHelper(
            3,
            serverAddress[src],
            serverAddress[receiver_id],
            sport,
            dport,
            MICE_SIZE_BYTES,
            maxBdp,
            maxRtt,
            Simulator::GetMaximumSimulationTime()
        );
        
        ApplicationContainer app = clientHelper.Install(n.Get(src));
        app.Start(Seconds(Simulator::Now().GetSeconds() + stag));
    }

    // Schedule next mice wave
    double next_wave_time = (wave_num + 1) * MICE_ARRIVAL_INTERVAL;
    if (next_wave_time < SIM_STOP_S) {
        Simulator::Schedule(Seconds(MICE_ARRIVAL_INTERVAL), ScheduleMiceWave, wave_num + 1);
    }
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
    #ifdef STAGGERED
    cc_mode_name += "/staggered";
    #endif
    // build directory path
    BASE_DIR = "data_out/" + scenario_name + "/" + cc_mode_name;

    // create directories
    std::string cmd = "mkdir -p " + BASE_DIR;
    system(cmd.c_str());

    // define file paths

    FCT_FILE        = BASE_DIR + "/fct-elephant-mice.txt";
    PCAP_PREFIX     = BASE_DIR + "/rdma-elephant-mice";
    DCQCN_LOG_FILE  = BASE_DIR + "/dcqcn-elephant-mice.csv";
    QUEUE_LOG_FILE  = BASE_DIR + "/queue-elephant-mice.csv";
    PACKET_LOG_FILE = BASE_DIR + "/rdma-elephant-mice.csv";
    // -----------------------------------------------------------------------
    // 1. CC-mode global config
    // -----------------------------------------------------------------------
    IntHeader::mode = IntHeader::NONE;  // DCQCN uses no INT header

    Config::SetDefault("ns3::QbbNetDevice::PauseTime",  UintegerValue(PAUSE_TIME));
    Config::SetDefault("ns3::QbbNetDevice::QcnEnabled", BooleanValue(true));

    // Create nodes: elephants + mice + receiver + switch
    for (uint32_t i = 0; i < total_nodes -2; i++) {
        n.Add(CreateObject<Node>());
    }
    n.Add(CreateObject<Node>());       // receiver
    Ptr<SwitchNode> sw = CreateObject<SwitchNode>();
    sw->SetAttribute("EcnEnabled", BooleanValue(true));
    sw->SetNodeType(1);
    n.Add(sw);

    InternetStackHelper internet;
    Ipv4GlobalRoutingHelper globalRoutingHelper;
    internet.SetRoutingHelper(globalRoutingHelper);
    internet.Install(n);

    // Pre-assign RDMA addresses for all servers
    serverAddress.resize(total_nodes -1);
    for (uint32_t i = 0; i < total_nodes -1; i++)
        serverAddress[i] = node_id_to_ip(i);

    // -----------------------------------------------------------------------
    // 2. Install 100G links
    // -----------------------------------------------------------------------
    QbbHelper qbb;
    qbb.SetDeviceAttribute("DataRate",   StringValue("100Gbps"));
    qbb.SetChannelAttribute("Delay",     StringValue("1us"));

    Ipv4AddressHelper ipv4Hlp;

    // Helper lambda – populate nbr2if for a just-installed link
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

    // node_i ── switch links (for all sources and receiver)
    std::vector<NetDeviceContainer> dNodes(total_nodes-2);
    for (uint32_t i = 0; i < total_nodes-2; i++) {
        dNodes[i] = qbb.Install(n.Get(i), sw);
        {
            Ptr<Ipv4> ip = n.Get(i)->GetObject<Ipv4>();
            ip->AddInterface(dNodes[i].Get(0));
            ip->AddAddress(1, Ipv4InterfaceAddress(serverAddress[i], Ipv4Mask(0xff000000)));
        }
        std::ostringstream base;
        base << "10.1." << (i + 1) << ".0";
        ipv4Hlp.SetBase(base.str().c_str(), "255.255.255.0");
        ipv4Hlp.Assign(dNodes[i]);
        registerLink(dNodes[i], n.Get(i), sw);
    }
    // receiver ── switch link
    NetDeviceContainer dReceiver = qbb.Install(n.Get(receiver_id), sw);
    {
        Ptr<Ipv4> ip = n.Get(receiver_id)->GetObject<Ipv4>();
        ip->AddInterface(dReceiver.Get(0));
        ip->AddAddress(1, Ipv4InterfaceAddress(serverAddress[receiver_id], Ipv4Mask(0xff000000)));
    }
    ipv4Hlp.SetBase("10.1.100.0", "255.255.255.0");
    ipv4Hlp.Assign(dReceiver);
    registerLink(dReceiver, n.Get(receiver_id), sw);

    // -----------------------------------------------------------------------
    // 3. Configure switch MMU (Dynamic Thresholds + ECN)
    // -----------------------------------------------------------------------
    {
        Ptr<QbbNetDevice> refDev = DynamicCast<QbbNetDevice>(dNodes[0].Get(0));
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
    // 4. Install RDMA driver on all servers (senders + receiver)
    // -----------------------------------------------------------------------
#if ENABLE_QP
    fct_output = fopen(FCT_FILE.c_str(), "w");
    NS_ASSERT_MSG(fct_output, "Could not open " << FCT_FILE
                  << " – make sure the 'data_out/' directory exists.");
    
    packet_log = fopen(PACKET_LOG_FILE.c_str(), "w");
    NS_ASSERT_MSG(packet_log, "Could not open data_out/rdma-elephant-mice.csv");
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
        rdma->m_rdma->TraceConnectWithoutContext("PacketEvent",
                                                 MakeBoundCallback(LogPacketEvent));
        rdma->m_rdma->TraceConnectWithoutContext("PacketReceiveEvent",
                                                 MakeBoundCallback(LogPacketEventRec));
    };

    // Install RDMA on all nodes including switch
    for (uint32_t i = 0; i <= receiver_id; i++)
        installRdma(n.Get(i));
#endif

    RdmaEgressQueue::ack_q_idx = 3;

    // -----------------------------------------------------------------------
    // 5. Routing
    // -----------------------------------------------------------------------
    CalculateRoutes();
    SetRoutingEntries();

    // -----------------------------------------------------------------------
    // 6. Compute BDP / RTT for all sender → receiver pairs
    // -----------------------------------------------------------------------
    Ptr<Node> receiver = n.Get(receiver_id);
    for (uint32_t i = 0; i < receiver_id; i++) {
        Ptr<Node> sender = n.Get(i);
        uint64_t delay   = pairDelay[sender][receiver];
        uint64_t txDelay = pairTxDelay[sender][receiver];
        uint64_t rtt     = delay * 2 + txDelay;
        uint64_t bw      = pairBw[i][receiver_id];
        uint64_t bdp     = rtt * bw / 1000000000 / 8;
        pairBdp[sender][receiver] = bdp;
        pairRtt[i][receiver_id] = rtt;
        if (bdp > maxBdp) maxBdp = bdp;
        if (rtt > maxRtt) maxRtt = rtt;
    }
    printf("maxRtt=%lu ns   maxBdp=%lu bytes\n", maxRtt, maxBdp);

    // -----------------------------------------------------------------------
    // 7. Configure switch CC
    // -----------------------------------------------------------------------
    sw->SetAttribute("CcMode",       UintegerValue(CC_MODE));
    sw->SetAttribute("MaxRtt",       UintegerValue(maxRtt));
    sw->SetAttribute("PowerEnabled", BooleanValue(false));

    Ipv4GlobalRoutingHelper::PopulateRoutingTables();

    // -----------------------------------------------------------------------
    // 8. Install elephant flows: long-lived, start at t=0
    // -----------------------------------------------------------------------
#if ENABLE_QP
    for (uint32_t src = 0; src < N_ELEPHANT_FLOWS; src++) {
        uint16_t sport = 10000 + src;
        uint16_t dport = 10000;
        
        RdmaClientHelper clientHelper(
            3,
            serverAddress[src],
            serverAddress[receiver_id],
            sport,
            dport,
            ELEPHANT_SIZE_BYTES,
            maxBdp,
            maxRtt,
            Simulator::GetMaximumSimulationTime()
        );
        
        ApplicationContainer app = clientHelper.Install(n.Get(src));
        app.Start(Seconds(0.0));
    }
    printf("Created %u elephant flows (%.1f MB each)\n", N_ELEPHANT_FLOWS, 
           ELEPHANT_SIZE_BYTES / 1e6);

    // -----------------------------------------------------------------------
    // 9. Schedule mice flow waves
    // -----------------------------------------------------------------------
    Simulator::Schedule(Seconds(0.0), ScheduleMiceWave, 0);
    printf("Scheduled %u mice waves (%.1f MB each, arriving every %.2f s)\n",
           N_MICE_WAVES, MICE_SIZE_BYTES / 1e6, MICE_ARRIVAL_INTERVAL);
#endif

    // -----------------------------------------------------------------------
    // 10. Pcap on key switch ports
    // -----------------------------------------------------------------------
    //qbb.EnablePcap(PCAP_PREFIX, dReceiver.Get(1), false);
    //qbb.EnablePcap(PCAP_PREFIX, dNodes[0].Get(1), false);

    // -----------------------------------------------------------------------
    // 11. DCQCN congestion-state logger
    // -----------------------------------------------------------------------
#if ENABLE_QP
    dcqcn_log = fopen(DCQCN_LOG_FILE.c_str(), "w");
    NS_ASSERT_MSG(dcqcn_log, "Could not open " << DCQCN_LOG_FILE
                  << " – make sure the 'data_out/' directory exists.");
    fprintf(dcqcn_log,
            "sender_id,receiver_id,time_ns,rate_bps,target_rate_bps,alpha,rp_stage,flow_num\n");
    Simulator::Schedule(NanoSeconds(DCQCN_SAMPLE_NS), LogDcqcnState);
    qlen_output = fopen(QUEUE_LOG_FILE.c_str(), "w");
    NS_ASSERT_MSG(qlen_output, "Could not open " << QUEUE_LOG_FILE
                  << " – make sure the 'data_out/' directory exists.");
    fprintf(qlen_output,
            "time_ns,switch_id,port_id,queue_occupancy\n");
    Simulator::Schedule(NanoSeconds(QUEUE_SAMPLE_NS), &monitor_buffer, &n);
#endif

    cout << "\nTopology : " << N_ELEPHANT_FLOWS << " elephants + " << N_MICE_FLOWS 
         << " mice senders ── 100G/1µs ── switch ── 100G/1µs ── receiver\n";
    cout << "CC mode  : DCQCN (cc_mode=" << CC_MODE << ")\n";
    cout << "Elephants: " << N_ELEPHANT_FLOWS << " × " << ELEPHANT_SIZE_BYTES / 1e6 
         << " MB (start at t=0, long-lived)\n";
    cout << "Mice     : " << N_MICE_WAVES << " waves of " << N_MICE_FLOWS << " flows × " 
         << MICE_SIZE_BYTES / 1e6 << " MB (arrive every " << MICE_ARRIVAL_INTERVAL << " s)\n";
    cout << "ECN      : Kmin=" << KMIN_100G << " KB  Kmax=" << KMAX_100G << " KB\n";
    cout << "Stop at  : " << SIM_STOP_S << " s\n";
    cout << "CC log   : " << DCQCN_LOG_FILE << " (sampled every " << DCQCN_SAMPLE_NS << " ns)\n\n";

    Simulator::Stop(Seconds(SIM_STOP_S));
    Simulator::Run();
    Simulator::Destroy();

    if (dcqcn_log)  fclose(dcqcn_log);
    if (fct_output) fclose(fct_output);
    if (packet_log) fclose(packet_log);
    if (qlen_output) fclose(qlen_output);

    cout << "\nDone. FCT results: " << FCT_FILE
         << "\n     CC log:       " << DCQCN_LOG_FILE
         << "\n     Packet log:   " << PACKET_LOG_FILE;
    return 0;
}

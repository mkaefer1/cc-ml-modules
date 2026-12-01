/* -*- Mode:C++; c-file-style:"gnu"; indent-tabs-mode:nil; -*- */
/*
 * DCQCN remote-dominant topology – emphasis on cross-layer traffic.
 *
 * Topology (all traffic is remote – no local sender/receiver pairs):
 *
 *  ┌─────────────────────────────────────────────────────────┐
 *  │                   CENTRAL MESH                          │
 *  │                                                         │
 *  │     Switch-W ────────────────── Switch-E                │
 *  │     (West)           100G/1µs       (East)              │
 *  │        |                                |               │
 *  │        |                                |               │
 *  │     Switch-C ─────────────────── Switch-E2              │
 *  │     (Central)       100G/1µs    (East-2)                │
 *  └─────────────────────────────────────────────────────────┘
 *     |          |                    |        |
 *
 *   S0 S1 S2    S3 S4              R0 R1 R2    R3 R4
 *   (West)    (Central)            (East)      (East2)
 *
 * Senders:
 *   S0, S1, S2: Attached to Switch-W (West cluster)
 *   S3, S4:     Attached to Switch-C (Central cluster)
 *
 * Receivers:
 *   R0, R1, R2: Attached to Switch-E (East cluster)
 *   R3, R4:     Attached to Switch-E2 (East-2 cluster)
 *
 * Traffic pattern:
 *   West senders (S0-S2) → East receivers (R0-R2):
 *     S0 → R0, R1, R2  (3 flows)
 *     S1 → R0, R1, R2  (3 flows)
 *     S2 → R0, R1, R2  (3 flows)
 *     Total: 9 flows, all cross Switch-W → Switch-E
 *
 *   Central senders (S3-S4) → East receivers (R0-R2):
 *     S3 → R0, R1, R2  (3 flows)
 *     S4 → R0, R1, R2  (3 flows)
 *     Total: 6 flows toward R0-R2
 *
 *   Central senders (S3-S4) → East2 receivers (R3-R4):
 *     S3 → R3, R4  (2 flows)
 *     S4 → R3, R4  (2 flows)
 *     Total: 4 flows toward R3-R4
 *
 *   Grand total: 19 flows
 *
 * Congestion hotspots:
 *   - Central link (Switch-W ↔ Switch-E): 9 West flows + 6 Central→E = 15 flows
 *   - R0-R2 ingress: 3×S0 + 3×S1 + 3×S2 + 2×S3 + 2×S4 = 13 flows in ~100 Gbps
 *   - R3-R4 ingress: 2×S3 + 2×S4 = 4 flows
 *
 * Build:
 *   ./ns3 build rdma_many_comp
 *
 * Run:
 *   mkdir -p mix
 *   ./ns3 run rdm_many_comp
 *
 * Outputs:
 *   mix/fct-remote-mesh.txt      – per-flow FCT (19 flows)
 *   mix/dcqcn-remote-mesh.csv    – per-sender DCQCN state
 *   mix/rdma-remote-mesh-*.pcap  – packet captures on central links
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

using namespace ns3;
using namespace std;

NS_LOG_COMPONENT_DEFINE("RDMA_MANY_COMP");

// ---------------------------------------------------------------------------
// Simulation parameters
// ---------------------------------------------------------------------------
const uint32_t CC_MODE         = 1;          // 1 = DCQCN
const uint32_t N_SENDERS       = 5;          // S0-S4: 3 on West, 2 on Central
const uint32_t N_RECEIVERS     = 5;          // R0-R4: 3 on East, 2 on East2
const uint32_t N_SWITCHES      = 4;          // West, Central, East, East2
const uint32_t PACKET_PAYLOAD  = 1000;
const double   PAUSE_TIME      = 5;          // µs
const double   SIM_STOP_S      = 0.02;       // 20 ms
const uint64_t FLOW_SIZE_BYTES = 10000000;   // 10 MB per flow

// DCQCN knobs
const double   ALPHA_RESUME    = 55;
const double   RP_TIMER        = 900;
const double   EWMA_GAIN       = 1.0 / 16;
const uint32_t FAST_RECOV      = 5;
const double   RATE_DEC_INTV   = 4;

// ECN thresholds
const uint32_t KMIN_100G       = 80;
const uint32_t KMAX_100G       = 320;
const double   PMAX_100G       = 0.2;
const uint32_t SWITCH_BUF_MB   = 64;

// Output files
const std::string FCT_FILE       = "mix/fct-remote-mesh.txt";
const std::string PCAP_PREFIX    = "mix/rdma-remote-mesh";
const std::string DCQCN_LOG_FILE = "mix/dcqcn-remote-mesh.csv";
const uint64_t    DCQCN_SAMPLE_NS = 5000;


// ---------------------------------------------------------------------------
// Global state
// ---------------------------------------------------------------------------
// Node layout:
//   n[0-2]    = S0-S2 (West senders)
//   n[3-4]    = S3-S4 (Central senders)
//   n[5-7]    = R0-R2 (East receivers)
//   n[8-9]    = R3-R4 (East2 receivers)
//   n[10-13]  = switches (West, Central, East, East2)
NodeContainer n;
std::vector<Ipv4Address> serverAddress;

struct Interface {
    uint32_t idx;
    bool     up;
    uint64_t delay;
    uint64_t bw;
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

vector<Ptr<SwitchNode>> switches;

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

    Ptr<RdmaDriver> rdma = n.Get(did)->GetObject<RdmaDriver>();
    rdma->m_rdma->DeleteRxQp(q->sip.Get(), q->m_pg, q->sport);
}

// ---------------------------------------------------------------------------
// Routing (BFS)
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
// DCQCN state logger
// ---------------------------------------------------------------------------
void LogDcqcnState()
{
    bool any_active = false;

    // Log for all sender→receiver pairs
    // S0-S2 → R0-R2 (West to East)
    for (uint32_t i = 0; i < 3; i++) {
        Ptr<RdmaDriver> rdmaS = n.Get(i)->GetObject<RdmaDriver>();
        for (uint32_t j = 0; j < 3; j++) {
            uint32_t recv_idx = 5 + j;
            Ipv4Address recvAddr = serverAddress[recv_idx];
            uint32_t sport = 10000 + j;
            Ptr<RdmaQueuePair> qp = rdmaS->m_rdma->GetQp(recvAddr.Get(), sport, 3);
            if (qp == nullptr) continue;
            any_active = true;
            fprintf(dcqcn_log, "%u,%u,%lu,%lu,%lu,%.6f,%u,%d,%d\n",
                    i, recv_idx, Simulator::Now().GetNanoSeconds(),
                    qp->m_rate.GetBitRate(), qp->mlx.m_targetRate.GetBitRate(),
                    qp->mlx.m_alpha, qp->mlx.m_rpTimeStage,
                    (int)qp->mlx.m_decrease_cnp_arrived,
                    (int)qp->mlx.m_alpha_cnp_arrived);
        }
    }

    // S3-S4 → R0-R2 (Central to East)
    for (uint32_t i = 3; i < 5; i++) {
        Ptr<RdmaDriver> rdmaS = n.Get(i)->GetObject<RdmaDriver>();
        for (uint32_t j = 0; j < 3; j++) {
            uint32_t recv_idx = 5 + j;
            Ipv4Address recvAddr = serverAddress[recv_idx];
            uint32_t sport = 10000 + j;
            Ptr<RdmaQueuePair> qp = rdmaS->m_rdma->GetQp(recvAddr.Get(), sport, 3);
            if (qp == nullptr) continue;
            any_active = true;
            fprintf(dcqcn_log, "%u,%u,%lu,%lu,%lu,%.6f,%u,%d,%d\n",
                    i, recv_idx, Simulator::Now().GetNanoSeconds(),
                    qp->m_rate.GetBitRate(), qp->mlx.m_targetRate.GetBitRate(),
                    qp->mlx.m_alpha, qp->mlx.m_rpTimeStage,
                    (int)qp->mlx.m_decrease_cnp_arrived,
                    (int)qp->mlx.m_alpha_cnp_arrived);
        }
    }

    // S3-S4 → R3-R4 (Central to East2)
    for (uint32_t i = 3; i < 5; i++) {
        Ptr<RdmaDriver> rdmaS = n.Get(i)->GetObject<RdmaDriver>();
        for (uint32_t j = 0; j < 2; j++) {
            uint32_t recv_idx = 8 + j;
            Ipv4Address recvAddr = serverAddress[recv_idx];
            uint32_t sport = 10003 + j;  // offset to avoid collision
            Ptr<RdmaQueuePair> qp = rdmaS->m_rdma->GetQp(recvAddr.Get(), sport, 3);
            if (qp == nullptr) continue;
            any_active = true;
            fprintf(dcqcn_log, "%u,%u,%lu,%lu,%lu,%.6f,%u,%d,%d\n",
                    i, recv_idx, Simulator::Now().GetNanoSeconds(),
                    qp->m_rate.GetBitRate(), qp->mlx.m_targetRate.GetBitRate(),
                    qp->mlx.m_alpha, qp->mlx.m_rpTimeStage,
                    (int)qp->mlx.m_decrease_cnp_arrived,
                    (int)qp->mlx.m_alpha_cnp_arrived);
        }
    }

    fflush(dcqcn_log);
    if (any_active)
        Simulator::Schedule(NanoSeconds(DCQCN_SAMPLE_NS), LogDcqcnState);
}

// ---------------------------------------------------------------------------
// Main
// ---------------------------------------------------------------------------
int main(int argc, char *argv[])
{
    IntHeader::mode = IntHeader::NONE;
    Config::SetDefault("ns3::QbbNetDevice::PauseTime",  UintegerValue(PAUSE_TIME));
    Config::SetDefault("ns3::QbbNetDevice::QcnEnabled", BooleanValue(true));

    // -----------------------------------------------------------------------
    // 1. Create nodes
    // -----------------------------------------------------------------------
    // Senders: S0-S2 (West), S3-S4 (Central)
    for (uint32_t i = 0; i < 5; i++)
        n.Add(CreateObject<Node>());

    // Receivers: R0-R2 (East), R3-R4 (East2)
    for (uint32_t i = 0; i < 5; i++)
        n.Add(CreateObject<Node>());

    // Switches: West, Central, East, East2
    for (uint32_t i = 0; i < 4; i++) {
        Ptr<SwitchNode> sw = CreateObject<SwitchNode>();
        sw->SetAttribute("EcnEnabled", BooleanValue(true));
        sw->SetNodeType(1);
        switches.push_back(sw);
        n.Add(sw);
    }

    InternetStackHelper internet;
    Ipv4GlobalRoutingHelper globalRoutingHelper;
    internet.SetRoutingHelper(globalRoutingHelper);
    internet.Install(n);

    serverAddress.resize(N_SENDERS + N_RECEIVERS);
    for (uint32_t i = 0; i < N_SENDERS + N_RECEIVERS; i++)
        serverAddress[i] = node_id_to_ip(i);

    // -----------------------------------------------------------------------
    // 2. Install links
    // -----------------------------------------------------------------------
    QbbHelper qbb;
    qbb.SetDeviceAttribute("DataRate",   StringValue("100Gbps"));

    Ipv4AddressHelper ipv4Hlp;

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

    // Store device containers for later access
    std::vector<NetDeviceContainer> dSenders(N_SENDERS);
    std::vector<NetDeviceContainer> dReceivers(N_RECEIVERS);
    std::vector<std::vector<NetDeviceContainer>> dSwitchLinks(N_SWITCHES);

    // Connect West senders (S0-S2) to Switch-West
    for (uint32_t i = 0; i < 3; i++) {
        qbb.SetChannelAttribute("Delay", StringValue("1us"));
        dSenders[i] = qbb.Install(n.Get(i), switches[0]);
        {
            Ptr<Ipv4> ip = n.Get(i)->GetObject<Ipv4>();
            ip->AddInterface(dSenders[i].Get(0));
            ip->AddAddress(1, Ipv4InterfaceAddress(serverAddress[i], Ipv4Mask(0xff000000)));
        }
        std::ostringstream base;
        base << "10.1." << (i + 1) << ".0";
        ipv4Hlp.SetBase(base.str().c_str(), "255.255.255.0");
        ipv4Hlp.Assign(dSenders[i]);
        registerLink(dSenders[i], n.Get(i), switches[0]);
    }

    // Connect Central senders (S3-S4) to Switch-Central
    for (uint32_t i = 3; i < 5; i++) {
        qbb.SetChannelAttribute("Delay", StringValue("1us"));
        dSenders[i] = qbb.Install(n.Get(i), switches[1]);
        {
            Ptr<Ipv4> ip = n.Get(i)->GetObject<Ipv4>();
            ip->AddInterface(dSenders[i].Get(0));
            ip->AddAddress(1, Ipv4InterfaceAddress(serverAddress[i], Ipv4Mask(0xff000000)));
        }
        std::ostringstream base;
        base << "10.1." << (i + 1) << ".0";
        ipv4Hlp.SetBase(base.str().c_str(), "255.255.255.0");
        ipv4Hlp.Assign(dSenders[i]);
        registerLink(dSenders[i], n.Get(i), switches[1]);
    }

    // Connect East receivers (R0-R2) to Switch-East
    for (uint32_t i = 0; i < 3; i++) {
        qbb.SetChannelAttribute("Delay", StringValue("1us"));
        uint32_t node_idx = 5 + i;
        dReceivers[i] = qbb.Install(n.Get(node_idx), switches[2]);
        {
            Ptr<Ipv4> ip = n.Get(node_idx)->GetObject<Ipv4>();
            ip->AddInterface(dReceivers[i].Get(0));
            ip->AddAddress(1, Ipv4InterfaceAddress(serverAddress[node_idx], Ipv4Mask(0xff000000)));
        }
        std::ostringstream base;
        base << "10.2." << (i + 1) << ".0";
        ipv4Hlp.SetBase(base.str().c_str(), "255.255.255.0");
        ipv4Hlp.Assign(dReceivers[i]);
        registerLink(dReceivers[i], n.Get(node_idx), switches[2]);
    }

    // Connect East2 receivers (R3-R4) to Switch-East2
    for (uint32_t i = 0; i < 2; i++) {
        qbb.SetChannelAttribute("Delay", StringValue("1us"));
        uint32_t node_idx = 8 + i;
        dReceivers[3 + i] = qbb.Install(n.Get(node_idx), switches[3]);
        {
            Ptr<Ipv4> ip = n.Get(node_idx)->GetObject<Ipv4>();
            ip->AddInterface(dReceivers[3 + i].Get(0));
            ip->AddAddress(1, Ipv4InterfaceAddress(serverAddress[node_idx], Ipv4Mask(0xff000000)));
        }
        std::ostringstream base;
        base << "10.2." << (4 + i) << ".0";
        ipv4Hlp.SetBase(base.str().c_str(), "255.255.255.0");
        ipv4Hlp.Assign(dReceivers[3 + i]);
        registerLink(dReceivers[3 + i], n.Get(node_idx), switches[3]);
    }

    // Central fabric: Full mesh between switches
    qbb.SetChannelAttribute("Delay", StringValue("500ns"));

    // West ↔ Central
    {
        NetDeviceContainer d = qbb.Install(switches[0], switches[1]);
        ipv4Hlp.SetBase("10.0.0.0", "255.255.255.0");
        ipv4Hlp.Assign(d);
        registerLink(d, switches[0], switches[1]);
    }

    // West ↔ East
    {
        NetDeviceContainer d = qbb.Install(switches[0], switches[2]);
        ipv4Hlp.SetBase("10.0.1.0", "255.255.255.0");
        ipv4Hlp.Assign(d);
        registerLink(d, switches[0], switches[2]);
    }

    // Central ↔ East
    {
        NetDeviceContainer d = qbb.Install(switches[1], switches[2]);
        ipv4Hlp.SetBase("10.0.2.0", "255.255.255.0");
        ipv4Hlp.Assign(d);
        registerLink(d, switches[1], switches[2]);
    }

    // Central ↔ East2
    {
        NetDeviceContainer d = qbb.Install(switches[1], switches[3]);
        ipv4Hlp.SetBase("10.0.3.0", "255.255.255.0");
        ipv4Hlp.Assign(d);
        registerLink(d, switches[1], switches[3]);
    }

    // -----------------------------------------------------------------------
    // 3. Configure switch MMU
    // -----------------------------------------------------------------------
    if (dSenders.size() > 0 && dSenders[0].GetN() > 0) {
        Ptr<QbbNetDevice> refDev = DynamicCast<QbbNetDevice>(dSenders[0].Get(0));
        if (refDev && refDev->GetChannel()) {
            uint64_t link_bps = refDev->GetDataRate().GetBitRate();
            Ptr<QbbChannel> ch = DynamicCast<QbbChannel>(refDev->GetChannel());
            if (ch) {
                uint64_t link_dly_ns = ch->GetDelay().GetTimeStep();

                // Apply same config to all switches
                for (auto &sw : switches) {
                    sw->m_mmu->SetAlphaIngress(1.0 / 8);
                    sw->m_mmu->SetAlphaEgress(UINT16_MAX);

                    uint64_t totalHeadroom = 0;
                    for (uint32_t j = 1; j < DynamicCast<Node>(sw)->GetNDevices(); j++) {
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
            }
        }
    }
    
    // -----------------------------------------------------------------------
    // 4. Install RDMA driver
    // -----------------------------------------------------------------------
#if ENABLE_QP
    fct_output = fopen(FCT_FILE.c_str(), "w");
    NS_ASSERT_MSG(fct_output, "Could not open " << FCT_FILE);

    auto installRdma = [&](Ptr<Node> node) {
        Ptr<RdmaHw> rdmaHw = CreateObject<RdmaHw>();
        rdmaHw->SetAttribute("ClampTargetRate",      BooleanValue(false));
        rdmaHw->SetAttribute("AlphaResumInterval",   DoubleValue(ALPHA_RESUME));
        rdmaHw->SetAttribute("RPTimer",              DoubleValue(RP_TIMER));
        rdmaHw->SetAttribute("FastRecoveryTimes",    UintegerValue(FAST_RECOV));
        rdmaHw->SetAttribute("EwmaGain",             DoubleValue(EWMA_GAIN));
        rdmaHw->SetAttribute("RateAI",               DataRateValue(DataRate("50Mb/s")));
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
        rdmaHw->SetAttribute("TargetUtil",           DoubleValue(0.95));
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
    };

    for (uint32_t i = 0; i < N_SENDERS + N_RECEIVERS; i++)
        installRdma(n.Get(i));
#endif

    RdmaEgressQueue::ack_q_idx = 3;

    // -----------------------------------------------------------------------
    // 5. Routing
    // -----------------------------------------------------------------------
    CalculateRoutes();
    SetRoutingEntries();

    // -----------------------------------------------------------------------
    // 6. Compute BDP / RTT
    // -----------------------------------------------------------------------
    // All pairs are remote, so we need to compute for all sender→receiver pairs
    for (uint32_t i = 0; i < N_SENDERS; i++) {
        // S0-S2 → R0-R2
        if (i < 3) {
            for (uint32_t j = 5; j < 8; j++) {
                Ptr<Node> sender = n.Get(i);
                Ptr<Node> recvr = n.Get(j);
                uint64_t delay   = pairDelay[sender][recvr];
                uint64_t txDelay = pairTxDelay[sender][recvr];
                uint64_t rtt     = delay * 2 + txDelay;
                uint64_t bw      = pairBw[i][j];
                uint64_t bdp     = rtt * bw / 1000000000 / 8;
                pairBdp[sender][recvr] = bdp;
                pairRtt[i][j] = rtt;
                if (bdp > maxBdp) maxBdp = bdp;
                if (rtt > maxRtt) maxRtt = rtt;
            }
        }
        // S3-S4 → R0-R2
        if (i >= 3) {
            for (uint32_t j = 5; j < 8; j++) {
                Ptr<Node> sender = n.Get(i);
                Ptr<Node> recvr = n.Get(j);
                uint64_t delay   = pairDelay[sender][recvr];
                uint64_t txDelay = pairTxDelay[sender][recvr];
                uint64_t rtt     = delay * 2 + txDelay;
                uint64_t bw      = pairBw[i][j];
                uint64_t bdp     = rtt * bw / 1000000000 / 8;
                pairBdp[sender][recvr] = bdp;
                pairRtt[i][j] = rtt;
                if (bdp > maxBdp) maxBdp = bdp;
                if (rtt > maxRtt) maxRtt = rtt;
            }
            // S3-S4 → R3-R4
            for (uint32_t j = 8; j < 10; j++) {
                Ptr<Node> sender = n.Get(i);
                Ptr<Node> recvr = n.Get(j);
                uint64_t delay   = pairDelay[sender][recvr];
                uint64_t txDelay = pairTxDelay[sender][recvr];
                uint64_t rtt     = delay * 2 + txDelay;
                uint64_t bw      = pairBw[i][j];
                uint64_t bdp     = rtt * bw / 1000000000 / 8;
                pairBdp[sender][recvr] = bdp;
                pairRtt[i][j] = rtt;
                if (bdp > maxBdp) maxBdp = bdp;
                if (rtt > maxRtt) maxRtt = rtt;
            }
        }
    }
    printf("maxRtt=%lu ns   maxBdp=%lu bytes\n", maxRtt, maxBdp);

    // -----------------------------------------------------------------------
    // 7. Configure switches
    // -----------------------------------------------------------------------
    for (auto &sw : switches) {
        sw->SetAttribute("CcMode",       UintegerValue(CC_MODE));
        sw->SetAttribute("MaxRtt",       UintegerValue(maxRtt));
        sw->SetAttribute("PowerEnabled", BooleanValue(false));
    }

    Ipv4GlobalRoutingHelper::PopulateRoutingTables();
    // -----------------------------------------------------------------------
    // 8. Install flows
    // -----------------------------------------------------------------------
#if ENABLE_QP
    // S0-S2 → R0-R2
    for (uint32_t i = 0; i < 3; i++) {
        for (uint32_t j = 5; j < 8; j++) {
            uint32_t sport = 10000 + (j - 5);
            RdmaClientHelper clientHelper(3, serverAddress[i], serverAddress[j],
                                          sport, 10000, FLOW_SIZE_BYTES,
                                          maxBdp, maxRtt,
                                          Simulator::GetMaximumSimulationTime());
            ApplicationContainer app = clientHelper.Install(n.Get(i));
            app.Start(Seconds(0.0));
        }
    }

    // S3-S4 → R0-R2
    for (uint32_t i = 3; i < 5; i++) {
        for (uint32_t j = 5; j < 8; j++) {
            uint32_t sport = 10000 + (j - 5);
            RdmaClientHelper clientHelper(3, serverAddress[i], serverAddress[j],
                                          sport, 10000, FLOW_SIZE_BYTES,
                                          maxBdp, maxRtt,
                                          Simulator::GetMaximumSimulationTime());
            ApplicationContainer app = clientHelper.Install(n.Get(i));
            app.Start(Seconds(0.0));
        }
    }

    // S3-S4 → R3-R4
    for (uint32_t i = 3; i < 5; i++) {
        for (uint32_t j = 8; j < 10; j++) {
            uint32_t sport = 10003 + (j - 8);
            RdmaClientHelper clientHelper(3, serverAddress[i], serverAddress[j],
                                          sport, 10000, FLOW_SIZE_BYTES,
                                          maxBdp, maxRtt,
                                          Simulator::GetMaximumSimulationTime());
            ApplicationContainer app = clientHelper.Install(n.Get(i));
            app.Start(Seconds(0.0));
        }
    }
#endif
    // -----------------------------------------------------------------------
    // 9. PCAP on central links
    // -----------------------------------------------------------------------
    // Capture on Switch-West to Switch-East (main bottleneck)
    {
        Ptr<Node> sw_w = DynamicCast<Node>(switches[0]);
        Ptr<Node> sw_e = DynamicCast<Node>(switches[2]);
        for (uint32_t i = 0; i < sw_w->GetNDevices(); i++) {
            Ptr<NetDevice> dev = sw_w->GetDevice(i);
            Ptr<QbbNetDevice> qbbdev = DynamicCast<QbbNetDevice>(dev);
            if (qbbdev && qbbdev->GetChannel()) {
                Ptr<QbbChannel> ch = DynamicCast<QbbChannel>(qbbdev->GetChannel());
                // Get devices on this channel
                if (ch->GetDevice(0) == qbbdev) {
                    Ptr<NetDevice> peer = ch->GetDevice(1);
                    if (peer && DynamicCast<Node>(peer->GetNode()) == sw_e) {
                        qbb.EnablePcap(PCAP_PREFIX, dev, false);
                        break;
                    }
                } else {
                    Ptr<NetDevice> peer = ch->GetDevice(0);
                    if (peer && DynamicCast<Node>(peer->GetNode()) == sw_e) {
                        qbb.EnablePcap(PCAP_PREFIX, dev, false);
                        break;
                    }
                }
            }
        }
    }

    // -----------------------------------------------------------------------
    // 10. DCQCN logger
    // -----------------------------------------------------------------------
#if ENABLE_QP
    dcqcn_log = fopen(DCQCN_LOG_FILE.c_str(), "w");
    NS_ASSERT_MSG(dcqcn_log, "Could not open " << DCQCN_LOG_FILE);
    fprintf(dcqcn_log,
            "sender_id,receiver_id,time_ns,rate_bps,target_rate_bps,alpha,rp_stage,decrease_cnp,alpha_cnp\n");
    Simulator::Schedule(NanoSeconds(DCQCN_SAMPLE_NS), LogDcqcnState);
#endif

    cout << "\n========== RDMA Remote-Heavy Mesh Topology ==========\n";
    cout << "Topology:\n";
    cout << "  West Cluster: S0,S1,S2 (senders)\n";
    cout << "  Central:      S3,S4    (mixed senders)\n";
    cout << "  East Cluster: R0,R1,R2 (receivers)\n";
    cout << "  East2 Cluster:R3,R4    (receivers)\n\n";
    cout << "  Switches: [West]--[East]  and  [Central]--[East2]\n";
    cout << "            (central mesh full connected, all 100G/500ns)\n\n";
    cout << "Traffic (ALL REMOTE – no local pairs):\n";
    cout << "  S0-S2 → R0-R2  (9 flows, West→East)\n";
    cout << "  S3-S4 → R0-R2  (6 flows, Central→East)\n";
    cout << "  S3-S4 → R3-R4  (4 flows, Central→East2)\n";
    cout << "  Total: 19 flows\n\n";
    cout << "Congestion hotspots:\n";
    cout << "  - Central link (West→East): 15 flows = 1500 Gbps offered\n";
    cout << "  - R0-R2 ingress: 13 flows = 1300 Gbps offered\n";
    cout << "  - R3-R4 ingress: 4 flows = 400 Gbps offered\n\n";
    cout << "CC mode: DCQCN\n";
    cout << "Stop at: " << SIM_STOP_S << " s\n";
    cout << "======================================================\n\n";

    Simulator::Stop(Seconds(SIM_STOP_S));
    Simulator::Run();
    Simulator::Destroy();

    if (dcqcn_log)  fclose(dcqcn_log);
    if (fct_output) fclose(fct_output);

    cout << "\nDone. Results:\n";
    cout << "  FCT:  " << FCT_FILE << "\n";
    cout << "  Log:  " << DCQCN_LOG_FILE << "\n";
    cout << "  PCAP: " << PCAP_PREFIX << "-*.pcap\n";
    return 0;
    
}

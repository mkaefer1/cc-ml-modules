/* -*- Mode:C++; c-file-style:"gnu"; indent-tabs-mode:nil; -*- */
/*
 * DCQCN simulation – BW reclamation scenario.
 *
 * Topology (N_NODES = 10):
 *   Senders 0–8 all send to receiver node 9 through a single switch.
 *   Senders depart one-by-one every 50 ms so DCQCN bandwidth reclamation
 *   is clearly visible as surviving senders ramp back up to line rate.
 *
 *   sender0 ─┐
 *   sender1  │
 *      :    ─┼── switch ── node9 (receiver)
 *   sender8 ─┘
 *
 * All links: 100 Gbps / 1 µs.
 *
 * Timeline:
 *   t=0.00s  senders 0–8 all start   → ~11.1 Gbps each  (9 senders)
 *   t=0.08s  sender 8 leaves          → ~12.5 Gbps each  (8 senders)
 *   t=0.13s  sender 6 leaves          → ~14.3 Gbps each  (7 senders)
 *   t=0.18s  sender 4 leaves          → ~16.7 Gbps each  (6 senders)
 *   t=0.23s  sender 2 leaves          → ~20.0 Gbps each  (5 senders)
 *   t=0.28s  sender 0 leaves          → ~25.0 Gbps each  (4 senders)
 *   t=0.35s  simulation ends          (senders 1,3,5,7 remain)
 *
 * Each 50 ms window is ~10× DCQCN convergence time, giving a clean
 * step-down → ramp-up → plateau pattern for every departure.
 *
 * Build:   ./ns3 build rdma_bw_reclaim
 * Run:     mkdir -p data_out && ./ns3 run examples/rdma_cc/rdma_bw_reclaim
 *
 * Outputs (under data_out/DYNAMIC/dcqcn/):
 *   fct-dynamic.txt   – one line per completed flow
 *   dcqcn-dynamic.csv – per-QP DCQCN state sampled every 5 µs
 *   queue-dynamic.csv – switch queue depths sampled every 500 ns
 *   rdma-dynamic.csv  – per-packet events (TX / ACK / CNP)
 */

#include <iostream>
#include <map>
#include <set>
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

NS_LOG_COMPONENT_DEFINE("RDMA_BW_RECLAIM");

// ===========================================================================
// Simulation parameters – tweak here
// ===========================================================================
const uint32_t CC_MODE        = 1;           // 1 = DCQCN
const uint32_t N_NODES        = 10;          // 9 senders + 1 receiver (node 9)
const uint32_t PACKET_PAYLOAD = 4096;        // bytes per RDMA packet
const double   PAUSE_TIME     = 5;           // PFC pause quantum (µs)
const double   SIM_STOP_S     = 0.35;        // simulation end (s)

// 600 MB – large enough to outlast all departures so flows never complete
// early and confuse the throughput plot.
const uint64_t FLOW_SIZE_BYTES = 600000000;

// ---------------------------------------------------------------------------
// DCQCN knobs
// Slightly more aggressive recovery (vs. default) so the bandwidth ramp-up
// after each departure is fast enough to be clearly visible in the plot.
// ---------------------------------------------------------------------------
const double   ALPHA_RESUME  = 55;
const double   RP_TIMER      = 20;           // µs  (was 20)
const double   EWMA_GAIN     = 1.0 / 16;
const uint32_t FAST_RECOV    = 5;            // fewer stages → enters HAI sooner (was 5)
const double   RATE_DEC_INTV = 4;

// ECN thresholds for 100 Gbps links
const uint32_t KMIN_100G    = 50;            // KB
const uint32_t KMAX_100G    = 250;           // KB
const double   PMAX_100G    = 0.5;
const uint32_t SWITCH_BUF_MB = 20;

// ---------------------------------------------------------------------------
// Staggered departure schedule
// One sender leaves every 50 ms.  The 50 ms gap is ~10× the DCQCN
// convergence time so surviving senders fully converge before the next event.
// ---------------------------------------------------------------------------
const double   DEPARTURE_TIMES[]    = { 0.08, 0.13, 0.18, 0.23, 0.28 };
const uint32_t DEPARTING_SENDERS[]  = {    8,    6,    4,    2,    0  };
const uint32_t N_DEPARTURES         = 5;

// Logging intervals
const uint64_t DCQCN_SAMPLE_NS = 5000;   // 5 µs
const uint64_t QUEUE_SAMPLE_NS = 500;    // 500 ns

// ===========================================================================
// Output paths (populated in main)
// ===========================================================================
std::string BASE_DIR;
std::string FCT_FILE;
std::string PCAP_PREFIX;
std::string DCQCN_LOG_FILE;
std::string QUEUE_LOG_FILE;
std::string PACKET_LOG_FILE;
const std::string SCENARIO_NAME = "DISAP";

// ===========================================================================
// Global simulation state
// ===========================================================================
// Node layout: n[0..N_NODES-1] = servers,  n[N_NODES] = switch
NodeContainer n;
std::vector<Ipv4Address> serverAddress;

// Active flow registry
std::map<std::pair<uint32_t,uint32_t>, ApplicationContainer> activeFlows;
std::map<std::pair<uint32_t,uint32_t>, uint16_t>             activeSports;
std::set<uint32_t>                                           activeNodes;

// ===========================================================================
// Link metadata
// ===========================================================================
struct Interface {
    uint32_t idx;
    bool     up;
    uint64_t delay; // ns
    uint64_t bw;    // bps
    Interface() : idx(0), up(false), delay(0), bw(0) {}
};

map<Ptr<Node>, map<Ptr<Node>, Interface>>         nbr2if;
map<Ptr<Node>, map<Ptr<Node>, vector<Ptr<Node>>>> nextHop;
map<Ptr<Node>, map<Ptr<Node>, uint64_t>>          pairDelay;
map<Ptr<Node>, map<Ptr<Node>, uint64_t>>          pairTxDelay;
map<uint32_t,  map<uint32_t,  uint64_t>>          pairBw;
map<Ptr<Node>, map<Ptr<Node>, uint64_t>>          pairBdp;
map<uint32_t,  map<uint32_t,  uint64_t>>          pairRtt;

uint64_t maxRtt = 0, maxBdp = 0;

// File handles
FILE *dcqcn_log   = nullptr;
FILE *fct_output  = nullptr;
FILE *packet_log  = nullptr;
FILE *qlen_output = nullptr;

// ===========================================================================
// Address helpers
// ===========================================================================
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

// ===========================================================================
// QP completion callback – writes one FCT entry per finished flow
// ===========================================================================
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

    // Clean up receiver-side RX QP
    Ptr<RdmaDriver> rdma = n.Get(did)->GetObject<RdmaDriver>();
    rdma->m_rdma->DeleteRxQp(q->sip.Get(), q->m_pg, q->sport);
}

// ===========================================================================
// Flow management helpers
// ===========================================================================

/**
 * StartFlowBetween – create and arm a single RDMA flow src → dst.
 *
 * abs_start_s  absolute simulation time at which the flow should start (s).
 *              Internally converted to a relative delay from Simulator::Now()
 *              so Application::Start() fires at the right moment.
 * wave         used to differentiate port numbers if the same (src,dst) pair
 *              is reused across phases.
 */
void StartFlowBetween(
    uint32_t src, uint32_t dst,
    const std::vector<Ipv4Address>& serverAddr,
    uint64_t bdp, uint64_t rtt,
    uint64_t flow_size, double abs_start_s, uint16_t wave)
{
    NS_ASSERT_MSG(src != dst,          "Cannot create self-flow");
    NS_ASSERT_MSG(src < N_NODES && dst < N_NODES, "Invalid node index");

    // Unique port per (dst, wave) combination
    uint16_t sport = static_cast<uint16_t>(10000 + dst + wave * 100);
    uint16_t dport = static_cast<uint16_t>(10000 + wave * 100);

    RdmaClientHelper clientHelper(
        3,                              // priority group
        serverAddr[src], serverAddr[dst],
        sport, dport,
        flow_size, bdp, rtt,
        Simulator::GetMaximumSimulationTime());

    ApplicationContainer app = clientHelper.Install(n.Get(src));

    // Application::Start(t) treats t as a delay from NOW, not an absolute time
    Time relDelay = Seconds(abs_start_s) - Simulator::Now();
    app.Start(relDelay < Time(0) ? Time(0) : relDelay);

    auto key = std::make_pair(src, dst);
    activeFlows[key]  = app;
    activeSports[key] = sport;

    printf("[%.6f] Flow armed: %u → %u  sport=%u  fires_at=%.6fs\n",
           Simulator::Now().GetSeconds(), src, dst, sport, abs_start_s);
}

/**
 * StopAllFlowsFromNode – immediately stop every outgoing flow from src,
 * zero-out the TX QP so RdmaHw stops draining, and delete the RX QP on
 * the receiver so no stale state lingers.
 */
void StopAllFlowsFromNode(uint32_t src)
{
    std::vector<std::pair<uint32_t,uint32_t>> toRemove;

    for (auto &kv : activeFlows)
        if (kv.first.first == src)
            toRemove.push_back(kv.first);

    for (auto &key : toRemove) {
        uint32_t dst = key.second;

        activeFlows[key].Stop(Simulator::Now());
        activeFlows.erase(key);

        // Resolve the actual sport (fallback should never be needed)
        uint16_t sport = static_cast<uint16_t>(10000 + dst);
        if (activeSports.count(key)) {
            sport = activeSports[key];
            activeSports.erase(key);
        }

        // Cancel TX QP on sender
        Ptr<RdmaDriver> rdmaSrc = n.Get(src)->GetObject<RdmaDriver>();
        if (rdmaSrc) {
            Ptr<RdmaQueuePair> qp =
                rdmaSrc->m_rdma->GetQp(serverAddress[dst].Get(), sport, 3);
            if (qp) qp->m_size = 0;
        }

        // Delete RX QP on receiver
        Ptr<RdmaDriver> rdmaDst = n.Get(dst)->GetObject<RdmaDriver>();
        if (rdmaDst)
            rdmaDst->m_rdma->DeleteRxQp(serverAddress[src].Get(), 3, sport);

        printf("[%.6f] Stopped: %u → %u  sport=%u\n",
               Simulator::Now().GetSeconds(), src, dst, sport);
    }
}

// ===========================================================================
// Phase functions
// ===========================================================================

/**
 * StartPhase1 (t=0.00s)
 * All 9 senders (nodes 0–8) simultaneously start sending to receiver node 9.
 * With a 100 Gbps egress bottleneck DCQCN will converge to ~11.1 Gbps each.
 */
void StartPhase1(const std::vector<Ipv4Address>& serverAddr,
                 uint64_t bdp, uint64_t rtt)
{
    printf("\n[%.6f] ===== PHASE 1: senders 0-8 → node 9 =====\n",
           Simulator::Now().GetSeconds());
    activeNodes.clear();

    const uint32_t RECEIVER = N_NODES - 1;  // node 9
    for (uint32_t src = 0; src < RECEIVER; src++) {
        activeNodes.insert(src);
        StartFlowBetween(src, RECEIVER, serverAddr, bdp, rtt,
                         FLOW_SIZE_BYTES,
                         /*abs_start_s=*/0.0,
                         /*wave=*/0);
    }
    printf("[%.6f] Phase 1 armed: %lu senders active\n",
           Simulator::Now().GetSeconds(), activeNodes.size());
}

/**
 * RemoveSender (called once per departure event)
 * Stops the sender's flow, cleans up its QPs, and removes it from the
 * active-node set.  Surviving senders will receive less ECN feedback and
 * DCQCN will ramp their rates up to reclaim the freed bandwidth.
 */
void RemoveSender(uint32_t src)
{
    printf("\n[%.6f] ===== Removing sender %u  (%lu → %lu active) =====\n",
           Simulator::Now().GetSeconds(), src,
           activeNodes.size(), activeNodes.size() - 1);

    StopAllFlowsFromNode(src);
    activeNodes.erase(src);

    // Print expected new fair share
    size_t remaining = activeNodes.size();
    if (remaining > 0)
        printf("[%.6f] Expected fair share after convergence: %.1f Gbps each\n",
               Simulator::Now().GetSeconds(),
               100.0 / static_cast<double>(remaining));
}

/**
 * ScheduleDynamicPhases – single entry point that wires up all timed events.
 */
void ScheduleDynamicPhases(const std::vector<Ipv4Address>& serverAddr,
                           uint64_t bdp, uint64_t rtt)
{
    // t=0: all senders start
    Simulator::Schedule(Seconds(0.00), StartPhase1, serverAddr, bdp, rtt);

    // Staggered departures – one every 50 ms
    for (uint32_t i = 0; i < N_DEPARTURES; i++)
        Simulator::Schedule(Seconds(DEPARTURE_TIMES[i]),
                            RemoveSender,
                            DEPARTING_SENDERS[i]);
}

// ===========================================================================
// Routing
// ===========================================================================
void CalculateRoute(Ptr<Node> host)
{
    vector<Ptr<Node>> q;
    map<Ptr<Node>, int>      dis;
    map<Ptr<Node>, uint64_t> delay, txDelay, bw;

    q.push_back(host);
    dis[host] = 0; delay[host] = 0; txDelay[host] = 0;
    bw[host]  = 0xfffffffffffffffflu;

    for (int i = 0; i < (int)q.size(); i++) {
        Ptr<Node> now = q[i];
        int d = dis[now];
        for (auto &kv : nbr2if[now]) {
            if (!kv.second.up) continue;
            Ptr<Node> next = kv.first;
            if (dis.find(next) == dis.end()) {
                dis[next]     = d + 1;
                delay[next]   = delay[now]   + kv.second.delay;
                txDelay[next] = txDelay[now]
                              + PACKET_PAYLOAD * 1000000000lu * 8 / kv.second.bw;
                bw[next]      = min(bw[now], kv.second.bw);
                if (next->GetNodeType()) q.push_back(next);
            }
            if (d + 1 == dis[next])
                nextHop[next][host].push_back(now);
        }
    }
    for (auto &kv : delay)   pairDelay[kv.first][host]   = kv.second;
    for (auto &kv : txDelay) pairTxDelay[kv.first][host] = kv.second;
    for (auto &kv : bw)
        pairBw[kv.first->GetId()][host->GetId()] = kv.second;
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
            Ipv4Address dstAddr = dst->GetObject<Ipv4>()->GetAddress(1,0).GetLocal();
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

// ===========================================================================
// Loggers
// ===========================================================================

/**
 * LogDcqcnState – sampled every DCQCN_SAMPLE_NS.
 *
 * Looks up the active QP via activeSports so the port is always correct
 * regardless of the wave number used when the flow was created.
 *
 * CSV: sender_id, receiver_id, time_ns, rate_bps, target_rate_bps, alpha, rp_stage
 */
void LogDcqcnState()
{
    for (uint32_t src = 0; src < N_NODES; src++) {
        Ptr<RdmaDriver> rdmaSrc = n.Get(src)->GetObject<RdmaDriver>();

        for (uint32_t dst = 0; dst < N_NODES; dst++) {
            if (src == dst) continue;

            auto key = std::make_pair(src, dst);
            if (!activeSports.count(key)) continue;          // no active flow
            uint16_t sport = activeSports[key];

            Ptr<RdmaQueuePair> qp =
                rdmaSrc->m_rdma->GetQp(serverAddress[dst].Get(), sport, 3);

            if (qp != nullptr) {
                fprintf(dcqcn_log, "%u,%u,%lu,%lu,%lu,%.6f,%u\n",
                        src, dst,
                        Simulator::Now().GetNanoSeconds(),
                        qp->m_rate.GetBitRate(),
                        qp->mlx.m_targetRate.GetBitRate(),
                        qp->mlx.m_alpha,
                        qp->mlx.m_rpTimeStage);
            }
        }
    }
    fflush(dcqcn_log);
    Simulator::Schedule(NanoSeconds(DCQCN_SAMPLE_NS), LogDcqcnState);
}

/**
 * LogPacketEvent – called on every TX ACK processed by the sender.
 * CSV: time_ns, sender_id, receiver_id, flow_num, event, cnp,
 *      ack_delta, tx_delta, curr_rtt, rate_bps, pkt_size, alpha, flow_size
 */
void LogPacketEvent(Ptr<RdmaQueuePair> qp, CustomHeader &ch,
                    const std::string& event_type)
{
    if (!packet_log) return;

    uint32_t sender_id   = ip_to_node_id(qp->sip);
    uint32_t receiver_id = ip_to_node_id(qp->dip);
    uint8_t  cnp = (ch.ack.flags >> qbbHeader::FLAG_CNP) & 1;

    fprintf(packet_log, "%lu,%u,%u,%lu,%s,%u,%lu,%lu,%lu,%lu,%u,%.6f,%lu\n",
            Simulator::Now().GetNanoSeconds(),
            sender_id, receiver_id, qp->flowId,
            event_type.c_str(), cnp,
            qp->timing.ack_delta, qp->timing.tx_delta, qp->timing.curr_Rtt,
            qp->m_rate.GetBitRate(), qp->lastPktSize,
            qp->mlx.m_alpha, qp->m_size);
    fflush(packet_log);
}

/**
 * LogPacketEventRec – called on every data packet received.
 */
void LogPacketEventRec(Ptr<RdmaRxQueuePair> qp, CustomHeader &ch,
                       const std::string& event_type)
{
    if (!packet_log) return;

    uint32_t sender_id   = (qp->sip >> 8) & 0xffffu;
    uint32_t receiver_id = (qp->dip >> 8) & 0xffffu;
    uint8_t  ecnbits = ch.GetIpv4EcnBits();

    fprintf(packet_log, "%lu,%u,%u,%lu,%s,%u,%lu,%lu,%lu,%lu,%u,%.6f,%lu\n",
            Simulator::Now().GetNanoSeconds(),
            sender_id, receiver_id, qp->flowId,
            event_type.c_str(), ecnbits,
            0lu, 0lu, 0lu, 0lu, 0u, 0.0, 0lu);
    fflush(packet_log);
}

/**
 * monitor_buffer – sampled every QUEUE_SAMPLE_NS.
 * CSV: time_ns, switch_id, port_id, queue_occupancy (bytes)
 */
void monitor_buffer(NodeContainer *nc)
{
    uint64_t now = Simulator::Now().GetNanoSeconds();

    for (uint32_t i = 0; i < nc->GetN(); i++) {
        if (nc->Get(i)->GetNodeType() != 1) continue;
        Ptr<SwitchNode> sw = DynamicCast<SwitchNode>(nc->Get(i));

        for (uint32_t j = 0; j < sw->GetNDevices(); j++) {
            uint32_t total_bytes = 0;
            for (uint32_t k = 0; k < SwitchMmu::qCnt; k++)
                total_bytes += sw->m_mmu->egress_bytes[j][k];
            fprintf(qlen_output, "%lu,%u,%u,%u\n", now, i, j, total_bytes);
        }
    }
    fflush(qlen_output);
    Simulator::Schedule(NanoSeconds(QUEUE_SAMPLE_NS), &monitor_buffer, nc);
}

// ===========================================================================
// Main
// ===========================================================================
int main(int argc, char *argv[])
{
    // -----------------------------------------------------------------------
    // Output directories
    // -----------------------------------------------------------------------
    std::string cc_name;
    if      (CC_MODE == 1)  cc_name = "dcqcn";
    else if (CC_MODE == 11) cc_name = "ml";
    else                    cc_name = "mode_" + std::to_string(CC_MODE);

    BASE_DIR = "data_out/" + SCENARIO_NAME + "/" + cc_name;
    system(("mkdir -p " + BASE_DIR).c_str());

    FCT_FILE        = BASE_DIR + "/fct-disappear.txt";
    PCAP_PREFIX     = BASE_DIR + "/rdma-disappear";
    DCQCN_LOG_FILE  = BASE_DIR + "/dcqcn-disappear.csv";
    QUEUE_LOG_FILE  = BASE_DIR + "/queue-disappear.csv";
    PACKET_LOG_FILE = BASE_DIR + "/rdma-disappear.csv";

    // -----------------------------------------------------------------------
    // 1. Global NS-3 / QBB config
    // -----------------------------------------------------------------------
    IntHeader::mode = IntHeader::NONE;   // DCQCN uses no INT header
    Config::SetDefault("ns3::QbbNetDevice::PauseTime",  UintegerValue(PAUSE_TIME));
    Config::SetDefault("ns3::QbbNetDevice::QcnEnabled", BooleanValue(true));

    // -----------------------------------------------------------------------
    // 2. Create nodes: N_NODES servers + 1 switch
    // -----------------------------------------------------------------------
    for (uint32_t i = 0; i < N_NODES; i++)
        n.Add(CreateObject<Node>());

    Ptr<SwitchNode> sw = CreateObject<SwitchNode>();
    sw->SetAttribute("EcnEnabled", BooleanValue(true));
    sw->SetNodeType(1);
    n.Add(sw);   // index N_NODES in the container

    InternetStackHelper internet;
    Ipv4GlobalRoutingHelper globalRoutingHelper;
    internet.SetRoutingHelper(globalRoutingHelper);
    internet.Install(n);

    // Pre-assign RDMA addresses
    serverAddress.resize(N_NODES);
    for (uint32_t i = 0; i < N_NODES; i++)
        serverAddress[i] = node_id_to_ip(i);

    // -----------------------------------------------------------------------
    // 3. Install 100 Gbps / 1 µs links  (each server ↔ switch)
    // -----------------------------------------------------------------------
    QbbHelper qbb;
    qbb.SetDeviceAttribute("DataRate",  StringValue("100Gbps"));
    qbb.SetChannelAttribute("Delay",    StringValue("1us"));

    Ipv4AddressHelper ipv4Hlp;

    auto registerLink = [&](NetDeviceContainer &d, Ptr<Node> a, Ptr<Node> b) {
        Ptr<QbbNetDevice> devA = DynamicCast<QbbNetDevice>(d.Get(0));
        Ptr<QbbNetDevice> devB = DynamicCast<QbbNetDevice>(d.Get(1));
        uint64_t dly =
            DynamicCast<QbbChannel>(devA->GetChannel())->GetDelay().GetTimeStep();

        Interface ifA, ifB;
        ifA.idx   = devA->GetIfIndex(); ifA.up = true;
        ifA.delay = dly; ifA.bw = devA->GetDataRate().GetBitRate();
        ifB.idx   = devB->GetIfIndex(); ifB.up = true;
        ifB.delay = dly; ifB.bw = devB->GetDataRate().GetBitRate();
        nbr2if[a][b] = ifA;
        nbr2if[b][a] = ifB;
    };

    std::vector<NetDeviceContainer> dNodes(N_NODES);
    for (uint32_t i = 0; i < N_NODES; i++) {
        dNodes[i] = qbb.Install(n.Get(i), sw);
        {
            Ptr<Ipv4> ip = n.Get(i)->GetObject<Ipv4>();
            ip->AddInterface(dNodes[i].Get(0));
            ip->AddAddress(1, Ipv4InterfaceAddress(serverAddress[i],
                                                   Ipv4Mask(0xff000000)));
        }
        std::ostringstream base;
        base << "10.1." << (i + 1) << ".0";
        ipv4Hlp.SetBase(base.str().c_str(), "255.255.255.0");
        ipv4Hlp.Assign(dNodes[i]);
        registerLink(dNodes[i], n.Get(i), sw);
    }

    // -----------------------------------------------------------------------
    // 4. Switch MMU – Dynamic Thresholds + ECN
    // -----------------------------------------------------------------------
    {
        Ptr<QbbNetDevice> refDev  = DynamicCast<QbbNetDevice>(dNodes[0].Get(0));
        uint64_t link_bps    = refDev->GetDataRate().GetBitRate();
        uint64_t link_dly_ns =
            DynamicCast<QbbChannel>(refDev->GetChannel())->GetDelay().GetTimeStep();

        sw->m_mmu->SetAlphaIngress(1.0 / 8);
        sw->m_mmu->SetAlphaEgress(UINT16_MAX);

        uint64_t totalHeadroom = 0;
        for (uint32_t j = 1; j < sw->GetNDevices(); j++) {
            for (uint32_t qu = 0; qu < 8; qu++) {
                sw->m_mmu->ConfigEcn(j, KMIN_100G, KMAX_100G, PMAX_100G);
                uint32_t hroom =
                    (uint32_t)(link_bps * link_dly_ns / 8 / 1000000000) * 3;
                sw->m_mmu->SetHeadroom(hroom, j, qu);
                totalHeadroom += hroom;
            }
        }
        uint64_t pool = (uint64_t)SWITCH_BUF_MB * 1024 * 1024;
        sw->m_mmu->SetBufferPool(pool + totalHeadroom);
        sw->m_mmu->SetIngressPool(pool);
        sw->m_mmu->SetEgressLosslessPool(pool);
        sw->m_mmu->node_id = sw->GetId();
    }

    // -----------------------------------------------------------------------
    // 5. Install RDMA drivers on all server nodes
    // -----------------------------------------------------------------------
#if ENABLE_QP
    fct_output = fopen(FCT_FILE.c_str(), "w");
    NS_ASSERT_MSG(fct_output,  "Cannot open " << FCT_FILE);

    packet_log = fopen(PACKET_LOG_FILE.c_str(), "w");
    NS_ASSERT_MSG(packet_log, "Cannot open " << PACKET_LOG_FILE);
    fprintf(packet_log,
            "time_ns,sender_id,receiver_id,flow_num,event,ecn,"
            "ack_delta,tx_delta,curr_rtt,rate_bps,pkt_size,alpha,flow_size\n");
    fflush(packet_log);

    auto installRdma = [&](Ptr<Node> node) {
        Ptr<RdmaHw> rdmaHw = CreateObject<RdmaHw>();
        rdmaHw->SetAttribute("ClampTargetRate",      BooleanValue(false));
        rdmaHw->SetAttribute("AlphaResumInterval",   DoubleValue(ALPHA_RESUME));
        rdmaHw->SetAttribute("RPTimer",              DoubleValue(RP_TIMER));
        rdmaHw->SetAttribute("FastRecoveryTimes",    UintegerValue(FAST_RECOV));
        rdmaHw->SetAttribute("EwmaGain",             DoubleValue(EWMA_GAIN));
        // More aggressive AI/HAI so rate ramp-up is clearly visible in the plot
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

    for (uint32_t i = 0; i < N_NODES; i++)
        installRdma(n.Get(i));
#endif

    RdmaEgressQueue::ack_q_idx = 3;

    // -----------------------------------------------------------------------
    // 6. Routing
    // -----------------------------------------------------------------------
    CalculateRoutes();
    SetRoutingEntries();

    // -----------------------------------------------------------------------
    // 7. Compute per-pair BDP and RTT
    // -----------------------------------------------------------------------
    for (uint32_t i = 0; i < N_NODES; i++) {
        for (uint32_t j = 0; j < N_NODES; j++) {
            if (i == j) continue;
            Ptr<Node> src = n.Get(i);
            Ptr<Node> dst = n.Get(j);

            uint64_t dly   = pairDelay[src][dst];
            uint64_t txdly = pairTxDelay[src][dst];
            uint64_t rtt   = dly * 2 + txdly;
            uint64_t bw    = pairBw[i][j];
            uint64_t bdp   = rtt * bw / 1000000000 / 8;

            pairRtt[i][j] = rtt;
            if (bdp > maxBdp) maxBdp = bdp;
            if (rtt > maxRtt) maxRtt = rtt;
        }
    }
    printf("maxRtt=%lu ns   maxBdp=%lu bytes\n", maxRtt, maxBdp);

    // -----------------------------------------------------------------------
    // 8. Switch CC config
    // -----------------------------------------------------------------------
    sw->SetAttribute("CcMode",       UintegerValue(CC_MODE));
    sw->SetAttribute("MaxRtt",       UintegerValue(maxRtt));
    sw->SetAttribute("PowerEnabled", BooleanValue(false));

    Ipv4GlobalRoutingHelper::PopulateRoutingTables();

    // -----------------------------------------------------------------------
    // 9. Schedule all phase transitions
    // -----------------------------------------------------------------------
#if ENABLE_QP
    ScheduleDynamicPhases(serverAddress, maxBdp, maxRtt);
#endif

    // -----------------------------------------------------------------------
    // 10. DCQCN state logger + queue monitor
    // -----------------------------------------------------------------------
#if ENABLE_QP
    dcqcn_log = fopen(DCQCN_LOG_FILE.c_str(), "w");
    NS_ASSERT_MSG(dcqcn_log, "Cannot open " << DCQCN_LOG_FILE);
    fprintf(dcqcn_log,
            "sender_id,receiver_id,time_ns,rate_bps,target_rate_bps,alpha,rp_stage\n");
    Simulator::Schedule(NanoSeconds(DCQCN_SAMPLE_NS), LogDcqcnState);

    qlen_output = fopen(QUEUE_LOG_FILE.c_str(), "w");
    NS_ASSERT_MSG(qlen_output, "Cannot open " << QUEUE_LOG_FILE);
    fprintf(qlen_output, "time_ns,switch_id,port_id,queue_occupancy\n");
    Simulator::Schedule(NanoSeconds(QUEUE_SAMPLE_NS), &monitor_buffer, &n);
#endif

    // -----------------------------------------------------------------------
    // 11. Print scenario summary and run
    // -----------------------------------------------------------------------
    cout << "\n" << string(70, '=') << "\n"
         << "  DCQCN BW Reclamation Scenario\n"
         << string(70, '=') << "\n"
         << "  Topology : " << N_NODES << " nodes — 100 Gbps / 1 µs — single switch\n"
         << "  Receiver : node " << (N_NODES - 1) << "\n"
         << "  Senders  : nodes 0–" << (N_NODES - 2) << "  (all → node 9)\n\n"
         << "  Departure schedule:\n";
    for (uint32_t i = 0; i < N_DEPARTURES; i++) {
        size_t remaining = (N_NODES - 1) - (i + 1);
        cout << "    t=" << DEPARTURE_TIMES[i] << "s  sender "
             << DEPARTING_SENDERS[i] << " leaves  →  "
             << remaining << " senders remain  (~"
             << (100.0 / remaining) << " Gbps each)\n";
    }
    cout << "\n  DCQCN settings:\n"
         << "    RPTimer=" << RP_TIMER << " µs  FastRecov=" << FAST_RECOV
         << "  RateAI=200 Mb/s  RateHAI=400 Mb/s\n"
         << "  ECN : Kmin=" << KMIN_100G << " KB  Kmax=" << KMAX_100G
         << " KB  Pmax=" << PMAX_100G << "\n"
         << "  Stop at : " << SIM_STOP_S << " s\n"
         << string(70, '=') << "\n\n";

    Simulator::Stop(Seconds(SIM_STOP_S));
    Simulator::Run();
    Simulator::Destroy();

    if (dcqcn_log)   fclose(dcqcn_log);
    if (fct_output)  fclose(fct_output);
    if (packet_log)  fclose(packet_log);
    if (qlen_output) fclose(qlen_output);

    cout << "\nDone.  Results written to " << BASE_DIR << "/\n"
         << "  FCT log   : " << FCT_FILE        << "\n"
         << "  DCQCN log : " << DCQCN_LOG_FILE  << "\n"
         << "  Queue log : " << QUEUE_LOG_FILE  << "\n"
         << "  Packet log: " << PACKET_LOG_FILE << "\n";

    return 0;
}
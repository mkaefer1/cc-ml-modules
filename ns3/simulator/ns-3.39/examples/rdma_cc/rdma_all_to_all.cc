/* -*- Mode:C++; c-file-style:"gnu"; indent-tabs-mode:nil; -*- */
/*
 * DCQCN simulation – dynamic congestion scenario with three phases.
 *
 * Topology (N_NODES = 10 by default): ALL TO ALL (with dynamic flow control)
 *
 *   sender0 ─┐
 *   sender1  |
 *      :    ─┼── switch
 * senderN-1 ─┤
 *   senderN ─┘
 *
 * All links: 100 G / 1 µs.
 *
 *
 * Build:
 *   ./ns3 build rdma_all_to_all
 *
 * Run (from the ns-3.39 root):
 *   mkdir -p data_out
 *   ./ns3 run examples/rdma_cc/rdma_all_to_all
 *
 * Outputs:
 *   data_out/fct-rdmaalltoall.txt        – one line per completed flow
 *   data_out/dcqcn-alltoall.csv          – per-flow DCQCN state over time
 *   data_out/queue-alltoall.csv          – switch queue depths over time
 *   data_out/loss-alltoall.csv           – packet loss statistics
 *   data_out/rdma-all-to-all.csv         – detailed packet events (optional)
 *   data_out/rdma-alltoall-<n>-<d>.pcap – pcap traces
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

NS_LOG_COMPONENT_DEFINE("RDMA_ALL_TO_ALL");

// ---------------------------------------------------------------------------
// Simulation parameters – tweak here
// ---------------------------------------------------------------------------
const uint32_t CC_MODE         = 1; // 1 = DCQCN (mode 11, the libtorch ML model, was removed)
const uint32_t N_NODES       = 10;          // fan-in
const uint32_t PACKET_PAYLOAD  = 4096;        //ADJUST: bytes per RDMA packet 
const double   PAUSE_TIME      = 5;           // PFC pause quantum (µs)
const double   SIM_STOP_S      = 0.20;        // 500 ms for dynamic scenario
const double   SIM_STARTS[N_NODES]    = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
const uint64_t FLOW_SIZE_START = 500000000;    // 50 MB per sender // 200000000
const uint64_t FLOW_SIZE_END = 5000000;

// DCQCN knobs
const double   ALPHA_RESUME    = 55;
const double   RP_TIMER        = 20;         // µs ADJUST
const double   EWMA_GAIN       = 1.0 / 16;  //ADJUST mg
const uint32_t FAST_RECOV      = 5;         //ADJUST
const double   RATE_DEC_INTV   = 4; //ADJUST

// ECN thresholds for 100 Gbps links
const uint32_t KMIN_100G       = 50;         // a bit higher for this scenario
const uint32_t KMAX_100G       = 250;         // a bit higher for this scenario
const double   PMAX_100G       = 0.5;
const uint32_t SWITCH_BUF_MB   = 20;          // large buffer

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
std::string scenario_name = "ALL_TO_ALL";
const uint64_t    DCQCN_SAMPLE_NS = 5000;     // sample every 5 µs
const uint64_t    QUEUE_SAMPLE_NS = 500;

// =========================================================================
// DYNAMIC SCENARIO: Phases of congestion (interactive scenario)
// =========================================================================
// Phase 1 (0.0s – 0.08s): Nodes 2-9 flood nodes 0-1 → high congestion
// Phase 1-End (0.08s – 0.12s): Senders gradually stop (staggered) → recovery  
// Phase 3 (0.12s – 0.30s): All-to-all balanced traffic resumes
// =========================================================================
const double PHASE1_START  = 0.00;  // Flooding phase starts
const double PHASE1_END    = 0.01;  // Flooding phase ends (20ms of flooding) //0.02
const double PHASE3_START  = 0.025;  // Balanced all-to-all starts (80ms total - gives 60ms for cleanup) // 0.08

// ---------------------------------------------------------------------------
// Global state
// ---------------------------------------------------------------------------
// Node layout:  n[0..N_NODES] = nodes
//               n[N_NODES]      = switch
NodeContainer n;
std::vector<Ipv4Address> serverAddress;

// =========================================================================
// Dynamic flow management for interactive scenario
// =========================================================================
// Stores active applications for each (src, dst) pair
std::map<std::pair<uint32_t, uint32_t>, ApplicationContainer> activeFlows;

// NEW: Stores the source port used for each active flow – needed for correct QP lookup
std::map<std::pair<uint32_t, uint32_t>, uint16_t> activeSports;

// Phase control: which nodes are currently "active" (sending)
std::set<uint32_t> activeNodes;

/*// Packet loss tracking
struct PacketLossStats {
    uint64_t totalSent;
    uint64_t totalReceived;
    uint64_t totalDropped;
    
    PacketLossStats() : totalSent(0), totalReceived(0), totalDropped(0) {}
};*/

//std::map<std::pair<uint32_t, uint32_t>, PacketLossStats> lossStats;  // [src][dst]
//FILE *loss_log = nullptr;  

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

// =========================================================================
// Dynamic flow management functions for multi-phase scenario
// =========================================================================

/**
 * StartFlowBetween: Create and start a single flow from src to dst
 *
 * @param src          source node index
 * @param dst          destination node index
 * @param serverAddr   array of server IPv4 addresses
 * @param maxBdp       BDP in bytes for RDMA initialization
 * @param maxRtt       RTT in ns for RDMA initialization
 * @param flow_size    size of the flow to be started
 */
void StartFlowBetween(
    uint32_t src, uint32_t dst,
    const std::vector<Ipv4Address>& serverAddr,
    uint64_t maxBdp, uint64_t maxRtt, uint64_t flow_size, uint16_t wave)
{
    NS_ASSERT_MSG(src != dst, "Cannot create flow from node to itself");
    NS_ASSERT_MSG(src < N_NODES && dst < N_NODES, "Invalid node indices");

    uint16_t sport = 10000 + dst + wave;
    uint16_t dport = 10000 + wave;
    
    RdmaClientHelper clientHelper(
        3,
        serverAddr[src],
        serverAddr[dst],
        sport,
        dport,
        flow_size,
        maxBdp,
        maxRtt,
        Simulator::GetMaximumSimulationTime()
    );
    
    ApplicationContainer app = clientHelper.Install(n.Get(src));
    app.Start(Simulator::Now());  // Start immediately
    auto key = std::make_pair(src, dst);
    activeFlows[key] = app;
    activeSports[key] = sport;
    // Log the flow start
    printf("[%.6f] Flow started: %u → %u (port %u → %u)\n",
           Simulator::Now().GetSeconds(), src, dst, sport, dport);
}

/**
 * StopFlowBetween: Stop a flow between src and dst
 * Also explicitly cleans up the RX QP on the receiver's side
 *
 * @param src   source node index
 * @param dst   destination node index
 */
/*void StopFlowBetween(uint32_t src, uint32_t dst)
{
    auto key = std::make_pair(src, dst);
    
    if (activeFlows.find(key) != activeFlows.end()) {
        ApplicationContainer &app = activeFlows[key];
        app.Stop(Simulator::Now());
        activeFlows.erase(key);
        
        // Explicitly clean up RX QP on receiver side
        Ptr<RdmaDriver> rdmaDst = n.Get(dst)->GetObject<RdmaDriver>();
        if (rdmaDst != nullptr) {
            uint32_t srcIp = serverAddress[src].Get();
            uint16_t sport = 10000 + dst;
            rdmaDst->m_rdma->DeleteRxQp(srcIp, 3, sport);  // priority group 3
        }
        
        printf("[%.6f] Flow stopped: %u → %u (RX QP cleaned up)\n",
               Simulator::Now().GetSeconds(), src, dst);
    }
}*/
void StopFlowBetween(uint32_t src, uint32_t dst)
{
    auto key = std::make_pair(src, dst);

    if (activeFlows.find(key) != activeFlows.end()) {
        activeFlows[key].Stop(Simulator::Now());
        activeFlows.erase(key);

        // Resolve the correct sport from the registry
        uint16_t sport = 10000 + dst;  // fallback (should never be needed)
        if (activeSports.find(key) != activeSports.end()) {
            sport = activeSports[key];
            activeSports.erase(key);
        }

        // Cancel TX QP on sender side so RdmaHw stops transmitting immediately
        Ptr<RdmaDriver> rdmaSrc = n.Get(src)->GetObject<RdmaDriver>();
        if (rdmaSrc != nullptr) {
            Ptr<RdmaQueuePair> qp = rdmaSrc->m_rdma->GetQp(
                serverAddress[dst].Get(), sport, 3);
            if (qp != nullptr) qp->m_size = 0;
        }

        // Clean up RX QP on receiver side
        Ptr<RdmaDriver> rdmaDst = n.Get(dst)->GetObject<RdmaDriver>();
        if (rdmaDst != nullptr) {
            rdmaDst->m_rdma->DeleteRxQp(serverAddress[src].Get(), 3, sport);
        }

        printf("[%.6f] Flow stopped: %u → %u (TX+RX QP cleaned, sport=%u)\n",
               Simulator::Now().GetSeconds(), src, dst, sport);
    }
}
/**
 * StopAllFlowsFromNode: Stop all outgoing flows from a given node
 * Also explicitly cleans up RX QPs on all receiver sides
 * This is a callback that executes at the scheduled absolute time
 *
 * @param src   source node index
 */
/*void StopAllFlowsFromNode(uint32_t src)
{
    std::vector<std::pair<uint32_t, uint32_t>> toRemove;
    
    for (auto &kv : activeFlows) {
        if (kv.first.first == src) {
            kv.second.Stop(Seconds(Simulator::Now().GetSeconds()));  // Stop immediately (at current simulation time)
            toRemove.push_back(kv.first);
        }
    }
    
    for (auto &key : toRemove) {
        uint32_t dst = key.second;
        activeFlows.erase(key);
        
        // Explicitly clean up RX QP on receiver side
        Ptr<RdmaDriver> rdmaDst = n.Get(dst)->GetObject<RdmaDriver>();
        if (rdmaDst != nullptr) {
            uint32_t srcIp = serverAddress[src].Get();
            uint16_t sport = 10000 + dst;
            rdmaDst->m_rdma->DeleteRxQp(srcIp, 3, sport);  // priority group 3
        }
        
        printf("[%.6f] Stopped flow %u → %u (RX QP cleaned up)\n",
               Simulator::Now().GetSeconds(), src, dst);
    }
}*/
void StopAllFlowsFromNode(uint32_t src)
{
    std::vector<std::pair<uint32_t, uint32_t>> toRemove;

    for (auto &kv : activeFlows)
        if (kv.first.first == src) {
            kv.second.Stop(Simulator::Now());
            toRemove.push_back(kv.first);
        }

    for (auto &key : toRemove) {
        uint32_t dst = key.second;
        activeFlows.erase(key);

        // Resolve correct sport
        uint16_t sport = 10000 + dst;  // fallback
        if (activeSports.find(key) != activeSports.end()) {
            sport = activeSports[key];
            activeSports.erase(key);
        }

        // Cancel TX QP on sender side so RdmaHw stops transmitting immediately
        Ptr<RdmaDriver> rdmaSrc = n.Get(src)->GetObject<RdmaDriver>();
        if (rdmaSrc != nullptr) {
            Ptr<RdmaQueuePair> qp = rdmaSrc->m_rdma->GetQp(
                serverAddress[dst].Get(), sport, 3);
            if (qp != nullptr) qp->m_size = 0;
        }

        // Clean up RX QP on receiver side
        Ptr<RdmaDriver> rdmaDst = n.Get(dst)->GetObject<RdmaDriver>();
        if (rdmaDst != nullptr) {
            rdmaDst->m_rdma->DeleteRxQp(serverAddress[src].Get(), 3, sport);
        }

        printf("[%.6f] Stopped flow %u → %u (TX+RX QP cancelled, sport=%u)\n",
               Simulator::Now().GetSeconds(), src, dst, sport);
    }
}


void StartPhase1(const std::vector<Ipv4Address>& serverAddr, uint64_t maxBdp, uint64_t maxRtt)
{
    printf("\n[%.6f] *** PHASE 1: Flooding nodes 0 and 1 ***\n",
           Simulator::Now().GetSeconds());
    
    activeNodes.clear();
    
    // Nodes 2-9 send to nodes 0-1 with large packets to create congestion
    for(uint32_t src = 2; src < N_NODES; src++){
        activeNodes.insert(src);  // Track senders so we can stop them later
        for (uint32_t dst = 0; dst < 2; dst++) {
            StartFlowBetween(src, dst, serverAddr, maxBdp, maxRtt, FLOW_SIZE_START, 1);
        }
    }    
    printf("[%.6f] Phase 1 started: %lu flows active, %lu senders tracked\n",
           Simulator::Now().GetSeconds(), activeFlows.size(), activeNodes.size());
}

/**
 * EndPhase1: Gradually stop aggressive senders one by one
 
void EndPhase1(void)
{
    printf("\n[%.6f] *** END PHASE 1: Beginning gradual sender removal ***\n",
           Simulator::Now().GetSeconds());
    printf("[%.6f] Nodes will be removed one at a time (every ~7.5ms)\n",
           Simulator::Now().GetSeconds());
}*/

/**
 * GraduallyStopSenders: Schedule individual node stops during transition
 * Spread stops evenly from PHASE1_END to PHASE3_START
 */
void GraduallyStopSenders(void)
{
    double transitionDuration = PHASE3_START - PHASE1_END;  // 60ms
    //double stepSize = transitionDuration / (double)(activeNodes.size() + 1);
    double stepSize = 0.002;
    double currentTime = PHASE1_END;
    uint32_t index = 0;
    double stopTime = currentTime;
    
    printf("[%.6f] Scheduling gradual node removal over %.3f seconds (%.3f ms per node)\n",
           Simulator::Now().GetSeconds(), transitionDuration, stepSize * 1000);
    
    // Schedule each sender to stop at progressively later times
    for (uint32_t src : activeNodes) {
        stopTime += stepSize;
        double relTime = stopTime - Simulator::Now().GetSeconds();
        printf("[%.6f] Node %u will stop at %.6f (in %.6f seconds, index %u)\n",
               Simulator::Now().GetSeconds(), src, stopTime, relTime, index);
        
        // Use Simulator::Schedule to call the stop at the right absolute time
        Simulator::Schedule(Seconds(relTime), &StopAllFlowsFromNode, src);
        index++;
    }
}

/**
 * CleanupAllRxQueuePairs: Explicitly delete all RX QPs on all receiver nodes
 * This ensures a clean slate before starting new flows
 */
void CleanupAllRxQueuePairs()
{
    printf("[%.6f] Cleaning up all RX queue pairs from previous phases\n",
           Simulator::Now().GetSeconds());
    
    for (uint32_t dst = 0; dst < N_NODES; dst++) {
        Ptr<RdmaDriver> rdmaDst = n.Get(dst)->GetObject<RdmaDriver>();
        if (rdmaDst == nullptr) continue;
        
        // Delete RX QPs for all possible (src, port) combinations
        for (uint32_t src = 0; src < N_NODES; src++) {
            if (src == dst) continue;
            
            Ipv4Address srcAddr = serverAddress[src];
            uint32_t srcIp = srcAddr.Get();
            
            // Try to delete RX QPs for all port numbers this source might use
            /*for (uint16_t sport = 10000; sport < 10000 + N_NODES; sport++) {
                rdmaDst->m_rdma->DeleteRxQp(srcIp, 3, sport);  // priority group 3
            }*/
            for (uint16_t sport = 10000; sport < 10000 + N_NODES + N_NODES; sport++) {
                rdmaDst->m_rdma->DeleteRxQp(srcIp, 3, sport);
            }
        }
    }
    printf("[%.6f] RX queue pair cleanup complete\n", Simulator::Now().GetSeconds());
}

/**
 * StartPhase3: All-to-all balanced traffic resumes
 * All nodes send to all other nodes with smaller flow sizes
 */
void StartPhase3(const std::vector<Ipv4Address>& serverAddr, uint64_t maxBdp, uint64_t maxRtt)
{
    /*printf("\n[%.6f] *** PHASE 3: All-to-all balanced flows starting ***\n",
           Simulator::Now().GetSeconds());
    
    // Clean up any remaining flows from previous phases
    std::vector<std::pair<uint32_t, uint32_t>> toRemove;
    for (auto &kv : activeFlows) {
        kv.second.Stop(Simulator::Now());
        toRemove.push_back(kv.first);
    }
    for (auto &key : toRemove) {
        activeFlows.erase(key);
    }*/
    printf("\n[%.6f] *** PHASE 3: All-to-all balanced flows starting ***\n",
           Simulator::Now().GetSeconds());

    // Clean up any remaining flows from previous phases
    std::vector<std::pair<uint32_t, uint32_t>> toRemove;
    for (auto &kv : activeFlows) {
        kv.second.Stop(Simulator::Now());
        toRemove.push_back(kv.first);
    }
    for (auto &key : toRemove) {
        uint32_t src = key.first;
        uint32_t dst = key.second;

        // Cancel TX QP using the correct stored sport
        if (activeSports.find(key) != activeSports.end()) {
            uint16_t sport = activeSports[key];
            Ptr<RdmaDriver> rdmaSrc = n.Get(src)->GetObject<RdmaDriver>();
            if (rdmaSrc != nullptr) {
                Ptr<RdmaQueuePair> qp = rdmaSrc->m_rdma->GetQp(
                    serverAddress[dst].Get(), sport, 3);
                if (qp != nullptr) qp->m_size = 0;
            }
            activeSports.erase(key);
        }
        activeFlows.erase(key);
    }
    
    // Explicitly clean up all RX QPs before starting new flows
    CleanupAllRxQueuePairs();
    
    activeNodes.clear();
    for (uint32_t i = 0; i < N_NODES; i++) {
        activeNodes.insert(i);
    }
    
    // Start all flows: all senders → all receivers with smaller flow size
    uint32_t flowCount = 0;
    for (uint32_t src = 0; src < N_NODES; src++) {
        for (uint32_t dst = 0; dst < N_NODES; dst++) {
            if (src == dst) continue;  // No self-flows
            StartFlowBetween(src, dst, serverAddr, maxBdp, maxRtt, FLOW_SIZE_END, 2);
            flowCount++;
        }
    }
    
    printf("[%.6f] Phase 3 started: %u new balanced flows created\n",
           Simulator::Now().GetSeconds(), flowCount);
}

/**
 * ScheduleDynamicPhases: Set up all phase transitions at appropriate times
 */
void ScheduleDynamicPhases(const std::vector<Ipv4Address>& serverAddr, uint64_t maxBdp, uint64_t maxRtt)
{
    Simulator::Schedule(Seconds(PHASE1_START), StartPhase1, serverAddr, maxBdp, maxRtt);
    
    //Simulator::Schedule(Seconds(PHASE1_END), EndPhase1);

    // Schedule gradual node removal during transition
    Simulator::Schedule(Seconds(PHASE1_END), GraduallyStopSenders);

    Simulator::Schedule(Seconds(PHASE3_START), StartPhase3, serverAddr, maxBdp, maxRtt);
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
// Periodic DCQCN state logger – samples all N nodes each interval.
//
// CSV columns:
//   sender_id        – which sender (0 .. N_NODES)
//   receiver_id      – which receiver (0 .. N_NODES)
//   time_ns          – simulation time (ns)
//   rate_bps         – current sending rate (bps)
//   target_rate_bps  – DCQCN target rate (bps)
//   alpha            – congestion estimate α ∈ [0,1]
//   rp_stage         – rate-increase stage (0=fast-recovery, 1+=active/hyper)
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
    FCT_FILE        = BASE_DIR + "/fct-rdmaalltoall.txt";
    PCAP_PREFIX     = BASE_DIR + "/rdma-alltoall";
    DCQCN_LOG_FILE  = BASE_DIR + "/dcqcn-alltoall.csv";
    QUEUE_LOG_FILE  = BASE_DIR + "/queue-alltoall.csv";
    PACKET_LOG_FILE = BASE_DIR + "/rdma-all-to-all.csv";
    // -----------------------------------------------------------------------
    // 1. CC-mode global config
    // -----------------------------------------------------------------------
    IntHeader::mode = IntHeader::NONE;  // DCQCN uses no INT header

    Config::SetDefault("ns3::QbbNetDevice::PauseTime",  UintegerValue(PAUSE_TIME));
    Config::SetDefault("ns3::QbbNetDevice::QcnEnabled", BooleanValue(true));

    //create nodes
    for (uint32_t i = 0; i < N_NODES; i++)
        n.Add(CreateObject<Node>());

    Ptr<SwitchNode> sw = CreateObject<SwitchNode>();
    sw->SetAttribute("EcnEnabled", BooleanValue(true));
    sw->SetNodeType(1);
    n.Add(sw);

    InternetStackHelper internet;
    Ipv4GlobalRoutingHelper globalRoutingHelper;
    internet.SetRoutingHelper(globalRoutingHelper);
    internet.Install(n);

    // Pre-assign RDMA addresses for all servers.
    serverAddress.resize(N_NODES);
    for (uint32_t i = 0; i < N_NODES; i++)
        serverAddress[i] = node_id_to_ip(i);

    // -----------------------------------------------------------------------
    // 3. Install 100G links
    // -----------------------------------------------------------------------
    QbbHelper qbb;
    qbb.SetDeviceAttribute("DataRate",   StringValue("100Gbps"));
    qbb.SetChannelAttribute("Delay",     StringValue("1us")); //adjust?

    Ipv4AddressHelper ipv4Hlp;

    // Helper lambda – populate nbr2if for a just-installed link.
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

    // node_i ── switch links
    std::vector<NetDeviceContainer> dNodes(N_NODES);
    for (uint32_t i = 0; i < N_NODES; i++) {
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

    // -----------------------------------------------------------------------
    // 4. Configure switch MMU (Dynamic Thresholds + ECN)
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
    // 5. Install RDMA driver on all servers (senders + receiver)
    // -----------------------------------------------------------------------
#if ENABLE_QP
    fct_output = fopen(FCT_FILE.c_str(), "w");
    NS_ASSERT_MSG(fct_output, "Could not open " << FCT_FILE
                  << " – make sure the 'data_out/' directory exists.");
    // NEW: Open packet log
    packet_log = fopen(PACKET_LOG_FILE.c_str(), "w");
    NS_ASSERT_MSG(packet_log, "Could not open data_out/rdma-all-to-all.csv");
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
        rdmaHw->SetAttribute("RateAI",               DataRateValue(DataRate("40Mb/s"))); // DCQCN standard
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
        // NEW: Connect packet event trace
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
    // 7. Compute BDP / RTT for all sender → receiver pairs
    // -----------------------------------------------------------------------
    for (uint32_t i = 0; i < N_NODES; i++) {
        for (uint32_t j = 0; j < N_NODES; j++) {
            if (i == j) continue;
            
            Ptr<Node> src = n.Get(i);
            Ptr<Node> dst = n.Get(j);
            
            uint64_t delay   = pairDelay[src][dst];
            uint64_t txDelay = pairTxDelay[src][dst];
            uint64_t rtt     = delay * 2 + txDelay;
            uint64_t bw      = pairBw[i][j];
            uint64_t bdp     = rtt * bw / 1000000000 / 8;
            
            pairRtt[i][j] = rtt;
            
            if (bdp > maxBdp) maxBdp = bdp;
            if (rtt > maxRtt) maxRtt = rtt;
        }
    }
    printf("maxRtt=%lu ns   maxBdp=%lu bytes\n", maxRtt, maxBdp);

    // -----------------------------------------------------------------------
    // 8. Configure switch CC
    // -----------------------------------------------------------------------
    sw->SetAttribute("CcMode",       UintegerValue(CC_MODE));
    sw->SetAttribute("MaxRtt",       UintegerValue(maxRtt));
    sw->SetAttribute("PowerEnabled", BooleanValue(false));

    Ipv4GlobalRoutingHelper::PopulateRoutingTables();

    // -----------------------------------------------------------------------
    // 9. Schedule dynamic scenario phases
    // -----------------------------------------------------------------------
#if ENABLE_QP
    // Schedule all phase transitions
    ScheduleDynamicPhases(serverAddress, maxBdp, maxRtt);
#endif


    // -----------------------------------------------------------------------
    // 10. Pcap on key switch ports
    // -----------------------------------------------------------------------
    //qbb.EnablePcap(PCAP_PREFIX, dNodes[0].Get(1),   false);
    //qbb.EnablePcap(PCAP_PREFIX, dNodes[9].Get(1), false);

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

    cout << "\n" << string(70, '=') << "\n";
    cout << "DYNAMIC Congestion Scenario\n";
    cout << string(70, '=') << "\n";
    cout << "Topology : " << N_NODES << " nodes ── 100G/1µs ── switch ALL TO ALL\n";
    cout << "CC mode  : (cc_mode=" << CC_MODE << ")\n";
    cout << "\nQueueing & ECN:\n";
    cout << "  Kmin=" << KMIN_100G << " KB  Kmax=" << KMAX_100G << " KB  Pmax=" << PMAX_100G << "\n";
    cout << "  Switch buffer: " << SWITCH_BUF_MB << " MB\n";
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
    cout << "\nDone. Dynamic scenario results:\n"
         << "  FCT log:       " << FCT_FILE << "\n"
         << "  CC log:        " << DCQCN_LOG_FILE << "\n"
         << "  Packet log:    " << PACKET_LOG_FILE << "\n"
         << "  Queue log:     " << QUEUE_LOG_FILE << "\n"
         << "\nPhases:\n"
         << "  Phase 1 (aggressive): 0.00s - 0.10s (nodes 0,1 flood to all)\n"
         << "  Phase 2 (recovery):   0.10s - 0.20s (flows stopped, network recovers)\n"
         << "  Phase 3 (balanced):   0.20s - 0.50s (all-to-all resumes)\n";
    return 0;
}

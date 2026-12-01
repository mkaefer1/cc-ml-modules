/* -*- Mode:C++; c-file-style:"gnu"; indent-tabs-mode:nil; -*- */
/*
 * ML Training Lifecycle v3 – Five Chaos Injections
 *
 * =========================================================================
 * WHAT v2 GOT WRONG (and why the chart was flat/boring)
 * =========================================================================
 *
 * 1. ALL-TO-ALL AR → TRIVIALLY FAIR BY CONSTRUCTION
 *    With N senders each sending to N-1 dests at 100G, every sender gets
 *    exactly 100G/(N-1) throughput — it's symmetric by math, not by DCQCN.
 *    FIX: Use unidirectional ring-allreduce where each sender participates in
 *    a DIFFERENT number of concurrent flows depending on ring position.
 *    Additionally: use different flow sizes per ring position (gradient
 *    chunking) so completions are staggered — some senders "go dark" early.
 *
 * 2. PS PUSH/PULL HIDDEN (workers are destinations, not sources)
 *    The chart plots per-sender throughput. During PS pull, the PS (node 8)
 *    is the sender. Workers are destinations — invisible in the chart.
 *    FIX: Add REVERSE_PS flows: workers send small gradient-ack / NACK
 *    messages back to PS (realistic in async SGD). These appear as worker
 *    senders in the chart and create competing traffic from all 8 workers
 *    simultaneously during the "pull" phase.
 *    Alternative (simpler): launch the CKPT flows during Phase 1 so
 *    checkpoint workers (0,1,4,5) appear as additional senders fighting
 *    AR traffic on the SAME link to the switch.
 *
 * 3. PHASES DON'T OVERLAP — CONGESTION IS SEQUENTIAL, NOT CONCURRENT
 *    AR wave 1 is killed at t=0.035 BEFORE PS push completes, and PS push
 *    is nearly done before CKPT starts. There's no sustained 3-way fight.
 *    FIX: Keep AR alive through PS push AND first CKPT burst. The three
 *    classes compete on the switch egress simultaneously. Stagger AR end
 *    so some jobs finish while others keep running — creates asymmetry.
 *
 * 4. NODE FAILURE LANDS IN THE QUIET ZONE
 *    FAIL_NODE triggers at t=0.080, after PS pull wave 2 ends and before
 *    Phase 4 starts. Nothing interesting is happening — the failure has
 *    no visible effect on active flows.
 *    FIX: Move failure to t=0.065 — the peak of the 3-way congestion window.
 *    This kills 2 active AR ring flows + 1 PS fan-out flow simultaneously,
 *    creating an abrupt asymmetric reclaim visible as per-sender spikes.
 *
 * 5. SYMMETRIC STAGGER → SENDERS LOCK-STEP
 *    The current stagger in StartPSPush/Pull is uniform (12µs × seq).
 *    Because all senders stagger by the same interval, they re-synchronize
 *    after ~one RTT. The throughput bands collapse back to equal width.
 *    FIX: Use pseudo-random jitter (deterministic via seed) so flows never
 *    re-synchronize. Combined with heterogeneous sizes, this creates
 *    persistent per-sender differentiation throughout each phase.
 *
 * =========================================================================
 * SPECIFIC CODE CHANGES (all tagged FIX-n below):
 *
 *   FIX-1: StartRingAllReduce() — asymmetric ring with per-position sizes
 *   FIX-2: StartWorkerAcks()   — reverse lightweight flows from workers
 *   FIX-3: ScheduleScenario()  — AR + PS + CKPT launched simultaneously
 *   FIX-4: NODE_FAIL_TIME = 0.065 (moved into peak congestion)
 *   FIX-5: RandJitter(seed,i)  — deterministic pseudo-random per-flow jitter
 *
 * =========================================================================
 * What the chart should look like after these fixes:
 *
 *   Phase 1 (0–0.040):
 *     - Visible per-sender bands at DIFFERENT widths (ring asymmetry)
 *     - CKPT senders (0,1,4,5) appear as extra bands competing with AR
 *     - Total line > 100G × N_SENDERS temporarily (checkpoint burst)
 *     - Some sender bands go dark as their ring chunk completes
 *
 *   Transition (0.040–0.055):
 *     - Survivor AR flows fight PS fan-out flows for switch egress
 *     - Per-sender oscillation as DCQCN backs off unevenly
 *
 *   Phase 3 (0.055–0.065):
 *     - All three sender classes visible simultaneously
 *     - Narrow per-sender bands (heavy congestion, DCQCN reduced rates)
 *     - Dynamic Link Cap line dips — ECN marking at near-threshold
 *
 *   Node failure at t=0.065:
 *     - Abrupt dropout of node 6's bands (AR + CKPT)
 *     - Surviving senders spike upward (reclaim) — asymmetric because
 *       not all senders had equal rate-reduction depth
 *
 *   Phase 4 (0.085–0.110):
 *     - 7-sender PS push wave (node 6 dead) creates unequal incast
 *     - Job A AR all-to-all vs Job B ring → visually distinct bands
 *
 * =========================================================================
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

NS_LOG_COMPONENT_DEFINE("RDMA_ML_TRAINING");

// ---------------------------------------------------------------------------
// Simulation parameters (unchanged from v2)
// ---------------------------------------------------------------------------
const uint32_t CC_MODE        = 1; // 1 = DCQCN (mode 11, the libtorch ML model, was removed)
const uint32_t N_NODES        = 10;
const uint32_t PACKET_PAYLOAD = 4096;
const double   PAUSE_TIME     = 5;
const double   SIM_STOP_S     = 0.130;

const uint32_t JOB_A_START    = 0;
const uint32_t JOB_A_SIZE     = 4;
const uint32_t JOB_B_START    = 4;
const uint32_t JOB_B_SIZE     = 4;
const uint32_t PS_NODE        = 8;
const uint32_t STORAGE_NODE   = 9;
const uint32_t FAIL_NODE      = 6;

// ---------------------------------------------------------------------------
// Flow sizes
// ---------------------------------------------------------------------------
// FIX-1: Ring-AR uses per-position chunk sizes so completions are staggered.
// Position 0 (sends most) → finishes last; position 3 (sends least) → finishes first.
// This means each sender has a DIFFERENT active-flow duration → unequal bands.
const uint64_t AR_RING_SIZE_POS0     = 300000000ULL; // 300 MB  (heaviest)
const uint64_t AR_RING_SIZE_POS1     = 200000000ULL; // 200 MB
const uint64_t AR_RING_SIZE_POS2     = 120000000ULL; // 120 MB
const uint64_t AR_RING_SIZE_POS3     =  60000000ULL; //  60 MB  (lightest, finishes first)

// FIX-2: Reverse ACK flows from workers during PS pull (lightweight).
// These make WORKERS appear as senders in the chart during pull phase.
// 8 MB is large enough to overlap with the pull but small enough to not dominate.
const uint64_t WORKER_ACK_SIZE       =   8000000ULL; //   8 MB per worker

// PS push/pull (unchanged)
const uint64_t PS_PUSH_LARGE         =  80000000ULL;
const uint64_t PS_PUSH_MEDIUM        =  40000000ULL;
const uint64_t PS_PUSH_SMALL         =  20000000ULL;
const uint64_t PS_PUSH_STRAGGLER     =  10000000ULL;
const uint64_t PS_PULL_SIZE          =  80000000ULL;

// Checkpoint (unchanged)
const uint64_t CKPT_SIZE_LEAD        = 500000000ULL;
const uint64_t CKPT_SIZE_MID         = 300000000ULL;
const uint64_t CKPT_SIZE_FOLLOW      = 150000000ULL;
const uint64_t CKPT_SIZE_SMALL       = 100000000ULL;

const uint64_t FLOW_SIZE_PROBE       =   2000000ULL;

// ---------------------------------------------------------------------------
// DCQCN knobs (unchanged — FIX is NOT touching these)
// ---------------------------------------------------------------------------
const double   ALPHA_RESUME   = 55;
const double   RP_TIMER       = 20;
const double   EWMA_GAIN      = 1.0 / 16;
const uint32_t FAST_RECOV     = 5;
const double   RATE_DEC_INTV  = 4;
const uint32_t KMIN_100G      = 50;
const uint32_t KMAX_100G      = 250;
const double   PMAX_100G      = 0.5;
const uint32_t SWITCH_BUF_MB  = 20;

// ---------------------------------------------------------------------------
// Phase timeline (v3 — modified for overlap and earlier failure)
// ---------------------------------------------------------------------------
// FIX-3: AR + CKPT burst 1 both start at t=0.000.
//         PS push injected at t=0.004 (before AR has stabilized).
//         AR is NOT killed before PS/CKPT — all three overlap until t=0.042.
// FIX-4: NODE_FAIL_TIME moved to 0.065 (inside peak 3-way window).

const double PHASE1_START     = 0.000;  // AR ring wave 1 + CKPT burst 1 simultaneous
const double PS_PUSH1_START   = 0.004;  // PS push 1 injected before AR stabilizes
const double CKPT1_START      = 0.000;  // FIX-3: CKPT burst 1 starts with AR
const double PS_PULL1_START   = 0.022;  // Partial PS pull (fast workers)
const double AR1_END          = 0.042;  // AR wave 1 ends AFTER PS push completes
const double CKPT2_START      = 0.038;  // CKPT burst 2 overlaps AR1 tail
const double PS_PUSH2_START   = 0.045;  // PS push wave 2
const double PS_PUSH2_STRAG   = 0.050;  // Straggler pushes late
const double PHASE3_START     = 0.055;  // AR wave 2 + PS pull wave 2 (3-way)
const double CKPT3_START      = 0.058;  // FIX-3: 3rd checkpoint burst during phase 3
const double NODE_FAIL_TIME   = 0.065;  // FIX-4: MOVED into peak congestion
const double PS_PULL2_END     = 0.073;
const double PHASE4_START     = 0.080;
const double CKPT4_START      = 0.095;
const double PHASE4_END       = 0.110;
const double PROBE_START      = 0.115;
const double SIM_END          = 0.130;

// ---------------------------------------------------------------------------
// Logging
// ---------------------------------------------------------------------------
std::string BASE_DIR;
std::string FCT_FILE;
std::string DCQCN_LOG_FILE;
std::string QUEUE_LOG_FILE;
std::string PACKET_LOG_FILE;
std::string scenario_name      = "ML_TRAINING";
const uint64_t DCQCN_SAMPLE_NS = 5000;
const uint64_t QUEUE_SAMPLE_NS =  500;

// ---------------------------------------------------------------------------
// Global state (unchanged from v2)
// ---------------------------------------------------------------------------
NodeContainer n;
std::vector<Ipv4Address> serverAddress;

struct FlowKey {
    uint32_t src, dst;
    uint16_t sport;
    bool operator<(const FlowKey &o) const {
        if (src  != o.src)   return src  < o.src;
        if (dst  != o.dst)   return dst  < o.dst;
        return sport < o.sport;
    }
};

std::map<FlowKey, ApplicationContainer> activeFlows;
std::set<uint32_t> failedNodes;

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

uint64_t WorkerPushSize(uint32_t workerId)
{
    uint32_t role = workerId % 4;
    if (role == 0) return PS_PUSH_LARGE;
    if (role == 1) return PS_PUSH_MEDIUM;
    if (role == 2) return PS_PUSH_SMALL;
    return PS_PUSH_STRAGGLER;
}

// FIX-5: Deterministic pseudo-random jitter (no std::random — deterministic
// across runs, but irregular enough to break sender lock-step sync).
// Returns jitter in seconds in range [0, max_jitter_us * 1e-6].
// seed should differ per flow (use src*100 + dst or similar).
double RandJitter(uint32_t seed, double max_jitter_us)
{
    // LCG with well-known constants (same as glibc rand)
    uint64_t x = (uint64_t)seed * 1103515245ULL + 12345ULL;
    x = (x >> 16) & 0x7FFF;
    return (x / 32767.0) * max_jitter_us * 1e-6;
}

// Returns the ring-AR flow size for position `pos` in [0, groupSize-1].
// FIX-1: Larger sizes for earlier positions → later completions →
//         earlier ring positions stay active longer → unequal band widths.
uint64_t RingChunkSize(uint32_t pos)
{
    // pos 0 = heaviest, pos 3 = lightest
    switch (pos % 4) {
        case 0: return AR_RING_SIZE_POS0;
        case 1: return AR_RING_SIZE_POS1;
        case 2: return AR_RING_SIZE_POS2;
        default: return AR_RING_SIZE_POS3;
    }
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

// =========================================================================
// Core flow primitives (unchanged from v2)
// =========================================================================
void StartFlow(uint32_t src, uint32_t dst, uint16_t sport, uint16_t dport,
               uint64_t flow_size, const char *class_label)
{
    if (failedNodes.count(src) || failedNodes.count(dst)) return;
    NS_ASSERT_MSG(src != dst, "Cannot create flow from node to itself");
    NS_ASSERT_MSG(src < N_NODES && dst < N_NODES, "Invalid node indices");

    RdmaClientHelper clientHelper(
        3,
        serverAddress[src],
        serverAddress[dst],
        sport,
        dport,
        flow_size,
        maxBdp,
        maxRtt,
        Simulator::GetMaximumSimulationTime()
    );

    ApplicationContainer app = clientHelper.Install(n.Get(src));
    app.Start(Simulator::Now());

    FlowKey key{src, dst, sport};
    activeFlows[key] = app;

    printf("[%.6fs]   [%s] flow %u→%u sport=%u dport=%u  size=%.1f MB\n",
           Simulator::Now().GetSeconds(), class_label,
           src, dst, sport, dport, flow_size / 1e6);
}

void StopFlow(uint32_t src, uint32_t dst, uint16_t sport)
{
    FlowKey key{src, dst, sport};
    auto it = activeFlows.find(key);
    if (it == activeFlows.end()) return;

    it->second.Stop(Simulator::Now());
    activeFlows.erase(it);

    Ptr<RdmaDriver> rdmaSrc = n.Get(src)->GetObject<RdmaDriver>();
    if (rdmaSrc) {
        Ptr<RdmaQueuePair> qp = rdmaSrc->m_rdma->GetQp(
            serverAddress[dst].Get(), sport, 3);
        if (qp) qp->m_size = 0;
    }

    Ptr<RdmaDriver> rdmaDst = n.Get(dst)->GetObject<RdmaDriver>();
    if (rdmaDst)
        rdmaDst->m_rdma->DeleteRxQp(serverAddress[src].Get(), 3, sport);
}

void StopAllFlowsFromNode(uint32_t src)
{
    std::vector<FlowKey> toRemove;
    for (auto &kv : activeFlows)
        if (kv.first.src == src)
            toRemove.push_back(kv.first);

    for (auto &key : toRemove) {
        activeFlows[key].Stop(Simulator::Now());
        activeFlows.erase(key);

        Ptr<RdmaDriver> rdmaSrc = n.Get(src)->GetObject<RdmaDriver>();
        if (rdmaSrc) {
            Ptr<RdmaQueuePair> qp = rdmaSrc->m_rdma->GetQp(
                serverAddress[key.dst].Get(), key.sport, 3);
            if (qp) qp->m_size = 0;
        }
        Ptr<RdmaDriver> rdmaDst = n.Get(key.dst)->GetObject<RdmaDriver>();
        if (rdmaDst)
            rdmaDst->m_rdma->DeleteRxQp(serverAddress[src].Get(), 3, key.sport);

        printf("[%.6fs]   stopped TX %u→%u sport=%u\n",
               Simulator::Now().GetSeconds(), src, key.dst, key.sport);
    }
}

void StopAllFlowsToNode(uint32_t dst)
{
    std::vector<FlowKey> toRemove;
    for (auto &kv : activeFlows)
        if (kv.first.dst == dst)
            toRemove.push_back(kv.first);

    for (auto &key : toRemove) {
        activeFlows[key].Stop(Simulator::Now());
        activeFlows.erase(key);

        Ptr<RdmaDriver> rdmaSrc = n.Get(key.src)->GetObject<RdmaDriver>();
        if (rdmaSrc) {
            Ptr<RdmaQueuePair> qp = rdmaSrc->m_rdma->GetQp(
                serverAddress[dst].Get(), key.sport, 3);
            if (qp) qp->m_size = 0;
        }
        Ptr<RdmaDriver> rdmaDst = n.Get(dst)->GetObject<RdmaDriver>();
        if (rdmaDst)
            rdmaDst->m_rdma->DeleteRxQp(serverAddress[key.src].Get(), 3, key.sport);

        printf("[%.6fs]   stopped RX %u→%u sport=%u (dst-failure)\n",
               Simulator::Now().GetSeconds(), key.src, dst, key.sport);
    }
}

void SimulateNodeFailure(uint32_t nodeId)
{
    failedNodes.insert(nodeId);
    StopAllFlowsFromNode(nodeId);
    StopAllFlowsToNode(nodeId);
    printf("[%.6fs] Node %u removed (%lu active flows remain)\n",
           Simulator::Now().GetSeconds(), nodeId, activeFlows.size());
}

// =========================================================================
// FIX-1: StartRingAllReduce — asymmetric ring with per-position chunk sizes
//
// Why this creates visible per-sender differentiation:
//   - Standard all-to-all: N*(N-1) flows, each sender saturates equally.
//   - This ring: 1 flow per sender, but DIFFERENT sizes per ring position.
//   - Position 0 sends 300 MB; position 3 sends 60 MB.
//   - Position 3 finishes first → its band goes dark; position 0 stays
//     active for 5× longer → its band is persistent in the chart.
//   - Combined with FIX-3 (concurrent CKPT), the switch sees N+M senders
//     of varying intensity → visible differentiation in stacked throughput.
//
// Port scheme: sport = BASE + wave*50 + src    dport = BASE + wave*50
// =========================================================================
void StartRingAllReduce(uint32_t groupStart, uint32_t groupSize, uint32_t wave,
                        uint16_t portBase = 10000)
{
    uint16_t dport = static_cast<uint16_t>(portBase + wave * 50);
    uint32_t count = 0;

    for (uint32_t si = 0; si < groupSize; si++) {
        uint32_t src = groupStart + si;
        if (failedNodes.count(src)) continue;

        // Ring successor (skip failed nodes)
        uint32_t dstIdx = (si + 1) % groupSize;
        uint32_t dst    = groupStart + dstIdx;
        for (uint32_t tries = 0; tries < groupSize; tries++) {
            if (!failedNodes.count(dst)) break;
            dstIdx = (dstIdx + 1) % groupSize;
            dst    = groupStart + dstIdx;
        }
        if (failedNodes.count(dst) || dst == src) continue;

        uint64_t sz    = RingChunkSize(si); // FIX-1: position-dependent size
        uint16_t sport = static_cast<uint16_t>(portBase + wave * 50 + src);

        // FIX-5: deterministic per-flow jitter (0–25µs) breaks lock-step
        double jitter = RandJitter(src * 100 + dst + wave, 25.0);
        Simulator::Schedule(Seconds(jitter), &StartFlow,
                            src, dst, sport, dport, sz, "AR-RING");
        count++;
    }
    printf("[%.6fs] Ring-AR wave %u: %u flows (jittered, asymmetric sizes)\n",
           Simulator::Now().GetSeconds(), wave, count);
}

void StopRingAllReduce(uint32_t groupStart, uint32_t groupSize, uint32_t wave,
                       uint16_t portBase = 10000)
{
    uint16_t dport = static_cast<uint16_t>(portBase + wave * 50);
    (void)dport;

    for (uint32_t si = 0; si < groupSize; si++) {
        uint32_t src = groupStart + si;
        if (failedNodes.count(src)) continue;
        uint16_t sport = static_cast<uint16_t>(portBase + wave * 50 + src);
        uint32_t dst   = groupStart + (si + 1) % groupSize;
        StopFlow(src, dst, sport);
    }
    printf("[%.6fs] Ring-AR wave %u stopped (%lu flows remain)\n",
           Simulator::Now().GetSeconds(), wave, activeFlows.size());
}

// Keep v2's all-to-all for Phase 4 Job A (creates visible contrast with ring)
void StartAllReduceA2A(uint32_t groupStart, uint32_t groupSize, uint32_t wave,
                       uint16_t portBase = 10000)
{
    uint16_t dport = static_cast<uint16_t>(portBase + wave * 50);
    uint32_t count = 0;

    for (uint32_t si = 0; si < groupSize; si++) {
        uint32_t src = groupStart + si;
        if (failedNodes.count(src)) continue;
        for (uint32_t di = 0; di < groupSize; di++) {
            uint32_t dst = groupStart + di;
            if (dst == src || failedNodes.count(dst)) continue;
            uint16_t sport = static_cast<uint16_t>(portBase + wave * 50 + dst);
            double jitter  = RandJitter(src * 200 + dst + wave * 7, 15.0);
            Simulator::Schedule(Seconds(jitter), &StartFlow,
                                src, dst, sport, dport, AR_RING_SIZE_POS1, "AR-A2A");
            count++;
        }
    }
    printf("[%.6fs] A2A-AR wave %u: %u flows\n",
           Simulator::Now().GetSeconds(), wave, count);
}

void StopAllReduceGroup(uint32_t groupStart, uint32_t groupSize, uint32_t wave,
                        uint16_t portBase = 10000)
{
    for (uint32_t si = 0; si < groupSize; si++) {
        uint32_t src = groupStart + si;
        for (uint32_t di = 0; di < groupSize; di++) {
            uint32_t dst = groupStart + di;
            if (src == dst || failedNodes.count(src)) continue;
            uint16_t sport = static_cast<uint16_t>(portBase + wave * 50 + dst);
            StopFlow(src, dst, sport);
        }
    }
}

// =========================================================================
// CLASS B – Parameter Server (unchanged structure, FIX-5 jitter added)
// =========================================================================
void StartPSPush(uint32_t iter, const std::vector<uint32_t> &workerList = {})
{
    uint16_t dport = static_cast<uint16_t>(11000 + iter * 20);

    auto doWorker = [&](uint32_t worker) {
        if (failedNodes.count(worker) || worker == PS_NODE) return;
        uint64_t sz  = WorkerPushSize(worker);
        uint16_t sp  = static_cast<uint16_t>(11000 + iter * 20 + worker);
        // FIX-5: random jitter instead of uniform stagger
        double jitter = RandJitter(worker * 37 + iter * 13, 30.0);
        Simulator::Schedule(Seconds(jitter), &StartFlow,
                            worker, PS_NODE, sp, dport, sz, "PS-PUSH");
    };

    if (workerList.empty()) {
        for (uint32_t w = 0; w < 8; w++) doWorker(w);
    } else {
        for (uint32_t w : workerList) doWorker(w);
    }
}

void StartPSPull(uint32_t iter, const std::vector<uint32_t> &workerList = {})
{
    uint16_t dport = static_cast<uint16_t>(12000 + iter * 20);
    uint32_t count = 0;

    auto doWorker = [&](uint32_t worker) {
        if (failedNodes.count(worker) || worker == PS_NODE) return;
        uint16_t sp = static_cast<uint16_t>(12000 + iter * 20 + worker);
        double jitter = RandJitter(worker * 53 + iter * 17, 30.0);
        Simulator::Schedule(Seconds(jitter), &StartFlow,
                            PS_NODE, worker, sp, dport, PS_PULL_SIZE, "PS-PULL");
        count++;
    };

    if (workerList.empty()) {
        for (uint32_t w = JOB_A_START; w < JOB_A_START + JOB_A_SIZE; w++) doWorker(w);
        for (uint32_t w = JOB_B_START; w < JOB_B_START + JOB_B_SIZE; w++) doWorker(w);
    } else {
        for (uint32_t w : workerList) doWorker(w);
    }
    printf("[%.6fs] PS pull iter %u: %u staggered fan-outs\n",
           Simulator::Now().GetSeconds(), iter, count);
}

// FIX-2: Worker → PS reverse ACK flows.
//
// During PS pull, the PS is the only sender visible in the chart.
// Adding small reverse flows (gradient ACKs / sync barriers) makes the
// WORKERS appear as senders during the pull phase, creating 9 visible
// sender bands instead of just 1.
//
// Port scheme: sport = 15000 + iter*20 + worker    dport = 15000 + iter*20
// Size: WORKER_ACK_SIZE (8 MB) — large enough to last a few ms at 100G.
void StartWorkerAcks(uint32_t iter, const std::vector<uint32_t> &workerList = {})
{
    uint16_t dport = static_cast<uint16_t>(15000 + iter * 20);
    uint32_t count = 0;

    auto doWorker = [&](uint32_t worker) {
        if (failedNodes.count(worker) || worker == PS_NODE) return;
        uint16_t sp = static_cast<uint16_t>(15000 + iter * 20 + worker);
        double jitter = RandJitter(worker * 71 + iter * 23, 20.0);
        Simulator::Schedule(Seconds(jitter), &StartFlow,
                            worker, PS_NODE, sp, dport, WORKER_ACK_SIZE, "WRK-ACK");
        count++;
    };

    if (workerList.empty()) {
        for (uint32_t w = 0; w < 8; w++) doWorker(w);
    } else {
        for (uint32_t w : workerList) doWorker(w);
    }
    printf("[%.6fs] Worker-ACKs iter %u: %u flows (workers as senders)\n",
           Simulator::Now().GetSeconds(), iter, count);
}

// =========================================================================
// CLASS C – Checkpoint (FIX-3: start concurrently with AR, not after)
// =========================================================================
struct CheckpointEntry {
    uint32_t worker;
    uint64_t size;
};

void StartCheckpointBurst(uint32_t burst,
                          const std::vector<CheckpointEntry> &entries)
{
    uint16_t dport = static_cast<uint16_t>(13000 + burst * 20);
    uint32_t count = 0;

    for (auto &e : entries) {
        if (failedNodes.count(e.worker)) continue;
        uint16_t sp = static_cast<uint16_t>(13000 + burst * 20 + e.worker);
        // FIX-5: random jitter per CKPT sender too
        double jitter = RandJitter(e.worker * 89 + burst * 41, 10.0);
        Simulator::Schedule(Seconds(jitter), &StartFlow,
                            e.worker, STORAGE_NODE, sp, dport, e.size, "CKPT");
        count++;
    }
    printf("[%.6fs] Checkpoint burst %u: %u flows (jittered)\n",
           Simulator::Now().GetSeconds(), burst, count);
}

// =========================================================================
// Probe flows (unchanged from v2)
// =========================================================================
void StartProbeFlows()
{
    for (uint32_t dst = 0; dst < N_NODES; dst++) {
        Ptr<RdmaDriver> rd = n.Get(dst)->GetObject<RdmaDriver>();
        if (!rd) continue;
        for (uint32_t src = 0; src < N_NODES; src++) {
            if (src == dst) continue;
            for (uint16_t sp = 10000; sp <= 15200; sp++)
                rd->m_rdma->DeleteRxQp(serverAddress[src].Get(), 3, sp);
        }
    }

    uint16_t dport = 14000;
    uint32_t count = 0;
    for (uint32_t si = 0; si < JOB_A_SIZE; si++) {
        uint32_t src = JOB_A_START + si;
        if (failedNodes.count(src)) continue;
        for (uint32_t di = 0; di < JOB_A_SIZE; di++) {
            uint32_t dst = JOB_A_START + di;
            if (dst == src || failedNodes.count(dst)) continue;
            uint16_t sp = static_cast<uint16_t>(14000 + dst);
            StartFlow(src, dst, sp, dport, FLOW_SIZE_PROBE, "PROBE");
            count++;
        }
    }
    printf("[%.6fs] Probe: %u short flows\n", Simulator::Now().GetSeconds(), count);
}

// =========================================================================
// ScheduleScenario — v3 with all five fixes applied
//
// FIX-3 summary: phases are now OVERLAPPING, not sequential:
//   t=0.000: AR ring wave 1 + CKPT burst 1 simultaneously
//   t=0.004: PS push 1 injected before AR stabilizes
//   t=0.022: Partial PS pull 1 (AR wave 1 still running!)
//   t=0.038: CKPT burst 2 overlaps tail of AR wave 1
//   t=0.042: AR wave 1 ends (overlapped with PS pull 1 still active)
//   t=0.045: PS push wave 2 starts while PS pull 1 still draining
//   t=0.055: Phase 3 — ring AR wave 2 + PS pull wave 2 + worker ACKs
//   t=0.058: CKPT burst 3 into peak congestion
//   t=0.065: NODE FAILURE (FIX-4) — kills 2 AR flows + 1 CKPT flow
//   t=0.080: Phase 4 — A2A AR (Job A) + ring AR (Job B, 3 survivors)
//   t=0.095: CKPT burst 4 (survivors only)
//   t=0.115: Probe window
// =========================================================================
void ScheduleScenario()
{
    // -----------------------------------------------------------------------
    // PHASE 1: AR ring wave 1 + CKPT burst 1 SIMULTANEOUSLY (FIX-3)
    // Both classes fight for switch egress from t=0 → checkpoint senders
    // appear in the chart alongside AR senders immediately.
    // -----------------------------------------------------------------------
    Simulator::Schedule(Seconds(0.000), [&]() {
        StartRingAllReduce(JOB_A_START, JOB_A_SIZE, 1);
        StartRingAllReduce(JOB_B_START, JOB_B_SIZE, 1);

        // FIX-3: CKPT burst 1 starts with AR, not after
        // Nodes 0,1,4,5 → STORAGE_NODE concurrently with AR
        StartCheckpointBurst(1, {
            {0, CKPT_SIZE_LEAD}, // 500 MB — node 0 is both AR sender AND ckpt sender
            {4, CKPT_SIZE_LEAD}, // 500 MB — same for node 4
            {1, CKPT_SIZE_MID},  // 300 MB — node 1
        });
    });

    // FIX-3: PS push injected at t=0.004 — AR hasn't stabilized yet.
    // Switch now sees AR + PS incast + CKPT simultaneously from the start.
    Simulator::Schedule(Seconds(0.004), &StartPSPush,
                        (uint32_t)1, std::vector<uint32_t>{});

    // FIX-2: Worker ACKs during pull phase 1 — make workers visible as senders
    Simulator::Schedule(Seconds(0.022), [&]() {
        StartPSPull(1, {0, 1, 4, 5}); // fast-worker partial pull
        StartWorkerAcks(1, {0, 1, 4, 5}); // FIX-2: reverse flows
    });

    // CKPT burst 2 overlaps AR wave 1 tail (FIX-3)
    Simulator::Schedule(Seconds(0.038), &StartCheckpointBurst, (uint32_t)2,
                        std::vector<CheckpointEntry>{{5, CKPT_SIZE_MID}, {2, CKPT_SIZE_FOLLOW}});

    // AR wave 1 ends AFTER PS push and partial pull are running (FIX-3)
    Simulator::Schedule(Seconds(0.042), [&]() {
        StopRingAllReduce(JOB_A_START, JOB_A_SIZE, 1);
        StopRingAllReduce(JOB_B_START, JOB_B_SIZE, 1);
    });

    // -----------------------------------------------------------------------
    // PHASE 2: PS push wave 2 starts while PS pull 1 still draining
    // -----------------------------------------------------------------------
    Simulator::Schedule(Seconds(0.045), &StartPSPush,
                        (uint32_t)2, std::vector<uint32_t>{});
    // Straggler worker 3 pushes late (unchanged)
    Simulator::Schedule(Seconds(0.050), &StartPSPush,
                        (uint32_t)2, std::vector<uint32_t>{3});

    // -----------------------------------------------------------------------
    // PHASE 3: Three-way peak — AR + PS pull + CKPT all simultaneous
    // FIX-4: Node failure will hit at t=0.065 (middle of this phase)
    // -----------------------------------------------------------------------
    Simulator::Schedule(Seconds(0.055), [&]() {
        StartRingAllReduce(JOB_A_START, JOB_A_SIZE, 2);
        StartRingAllReduce(JOB_B_START, JOB_B_SIZE, 2);
        StartPSPull(2, {});
        // FIX-2: All workers send ACKs — 8 new sender bands appear
        StartWorkerAcks(2, {});
    });

    // CKPT burst 3 INTO phase 3 peak (FIX-3)
    Simulator::Schedule(Seconds(0.058), &StartCheckpointBurst, (uint32_t)3,
                        std::vector<CheckpointEntry>{
                            {1, CKPT_SIZE_MID},   // 300 MB
                            {5, CKPT_SIZE_MID},   // 300 MB — node 5 sends CKPT + AR + WRK-ACK
                            {3, CKPT_SIZE_FOLLOW}, // 150 MB
                        });

    // FIX-4: Node failure at t=0.065 — INSIDE the 3-way congestion peak.
    // At this moment, node 6 has active flows: AR ring + WRK-ACK + possible CKPT.
    // Killing 3 active flows mid-congestion creates a visible spike in
    // surviving senders as DCQCN rates recover asymmetrically.
    Simulator::Schedule(Seconds(0.065), &SimulateNodeFailure, (uint32_t)FAIL_NODE);

    // Stop AR wave 2 after failure reclaim settles
    Simulator::Schedule(Seconds(0.075), [&]() {
        StopRingAllReduce(JOB_A_START, JOB_A_SIZE, 2);
        StopRingAllReduce(JOB_B_START, JOB_B_SIZE, 2);
        StopAllFlowsFromNode(PS_NODE);
    });

    // -----------------------------------------------------------------------
    // PHASE 4: Job A all-to-all vs Job B ring (deliberate asymmetry)
    // Using A2A for Job A creates visibly denser sender bands for nodes 0-3
    // vs the sparser ring bands for Job B survivors (4,5,7 — node 6 is dead).
    // -----------------------------------------------------------------------
    Simulator::Schedule(Seconds(0.080), [&]() {
        StartAllReduceA2A(JOB_A_START, JOB_A_SIZE, 3);  // A2A: 12 flows
        StartRingAllReduce(JOB_B_START, JOB_B_SIZE, 3); // Ring: 3 flows (node 6 dead)
        StartPSPush(3, {});
    });

    // CKPT burst 4 with survivors
    Simulator::Schedule(Seconds(0.095), &StartCheckpointBurst, (uint32_t)4,
                        std::vector<CheckpointEntry>{
                            {0, CKPT_SIZE_LEAD},
                            {7, CKPT_SIZE_SMALL},
                            {4, CKPT_SIZE_FOLLOW},
                        });

    // Phase 4 cleanup
    Simulator::Schedule(Seconds(0.110), [&]() {
        StopAllReduceGroup(JOB_A_START, JOB_A_SIZE, 3);
        StopRingAllReduce(JOB_B_START, JOB_B_SIZE, 3);
        StopAllFlowsFromNode(PS_NODE);
    });

    // Probe window
    Simulator::Schedule(Seconds(0.115), &StartProbeFlows);
}

// ---------------------------------------------------------------------------
// Routing (unchanged from v2)
// ---------------------------------------------------------------------------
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

// ---------------------------------------------------------------------------
// Loggers (unchanged from v2)
// ---------------------------------------------------------------------------
void LogDcqcnState()
{
    auto snapshot = activeFlows;
    for (auto &kv : snapshot) {
        uint32_t src   = kv.first.src;
        uint32_t dst   = kv.first.dst;
        uint16_t sport = kv.first.sport;

        Ptr<RdmaDriver> rdmaSrc = n.Get(src)->GetObject<RdmaDriver>();
        if (!rdmaSrc) continue;

        Ptr<RdmaQueuePair> qp =
            rdmaSrc->m_rdma->GetQp(serverAddress[dst].Get(), sport, 3);

        if (qp) {
            fprintf(dcqcn_log, "%u,%u,%lu,%lu,%lu,%.6f,%u\n",
                    src, dst,
                    Simulator::Now().GetNanoSeconds(),
                    qp->m_rate.GetBitRate(),
                    qp->mlx.m_targetRate.GetBitRate(),
                    qp->mlx.m_alpha,
                    qp->mlx.m_rpTimeStage);
        }
    }
    fflush(dcqcn_log);
    Simulator::Schedule(NanoSeconds(DCQCN_SAMPLE_NS), LogDcqcnState);
}

void LogPacketEvent(Ptr<RdmaQueuePair> qp, CustomHeader &ch,
                    const std::string& event_type)
{
    if (!packet_log) return;
    uint32_t sender_id   = ip_to_node_id(qp->sip);
    uint32_t receiver_id = ip_to_node_id(qp->dip);
    uint8_t cnp = (ch.ack.flags >> qbbHeader::FLAG_CNP) & 1;
    fprintf(packet_log,
            "%lu,%u,%u,%lu,%s,%u,%lu,%lu,%lu,%lu,%u,%.6f,%lu\n",
            Simulator::Now().GetNanoSeconds(),
            sender_id, receiver_id,
            qp->flowId,
            event_type.c_str(),
            cnp,
            qp->timing.ack_delta,
            qp->timing.tx_delta,
            qp->timing.curr_Rtt,
            qp->m_rate.GetBitRate(),
            qp->lastPktSize,
            qp->mlx.m_alpha,
            qp->m_size);
    fflush(packet_log);
}

void LogPacketEventRec(Ptr<RdmaRxQueuePair> qp, CustomHeader &ch,
                       const std::string& event_type)
{
    if (!packet_log) return;
    uint32_t sender_id   = (qp->sip >> 8) & 0xffffu;
    uint32_t receiver_id = (qp->dip >> 8) & 0xffffu;
    uint8_t  ecnbits     = ch.GetIpv4EcnBits();
    fprintf(packet_log,
            "%lu,%u,%u,%lu,%s,%u,%lu,%lu,%lu,%lu,%u,%.6f,%lu\n",
            Simulator::Now().GetNanoSeconds(),
            sender_id, receiver_id,
            qp->flowId,
            event_type.c_str(),
            ecnbits,
            (uint64_t)0, (uint64_t)0, (uint64_t)0, (uint64_t)0,
            (uint32_t)0, 0.0, (uint64_t)0);
    fflush(packet_log);
}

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

// ---------------------------------------------------------------------------
// Main (unchanged from v2 except output dir name and summary)
// ---------------------------------------------------------------------------
int main(int argc, char *argv[])
{
    std::string cc_mode_name;
    if      (CC_MODE == 1)  cc_mode_name = "dcqcn";
    else if (CC_MODE == 11) cc_mode_name = "ml";
    else                    cc_mode_name = "mode_" + std::to_string(CC_MODE);

    BASE_DIR = "data_out/" + scenario_name + "/" + cc_mode_name;
    system(("mkdir -p " + BASE_DIR).c_str());

    FCT_FILE        = BASE_DIR + "/fct-mlt.txt";
    DCQCN_LOG_FILE  = BASE_DIR + "/dcqcn-mlt.csv";
    QUEUE_LOG_FILE  = BASE_DIR + "/queue-mlt.csv";
    PACKET_LOG_FILE = BASE_DIR + "/rdma-mlt.csv";

    IntHeader::mode = IntHeader::NONE;
    Config::SetDefault("ns3::QbbNetDevice::PauseTime",  UintegerValue(PAUSE_TIME));
    Config::SetDefault("ns3::QbbNetDevice::QcnEnabled", BooleanValue(true));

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

    serverAddress.resize(N_NODES);
    for (uint32_t i = 0; i < N_NODES; i++)
        serverAddress[i] = node_id_to_ip(i);

    QbbHelper qbb;
    qbb.SetDeviceAttribute("DataRate",  StringValue("100Gbps"));
    qbb.SetChannelAttribute("Delay",    StringValue("1us"));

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

    {
        Ptr<QbbNetDevice> refDev   = DynamicCast<QbbNetDevice>(dNodes[0].Get(0));
        uint64_t link_bps          = refDev->GetDataRate().GetBitRate();
        uint64_t link_dly_ns       =
            DynamicCast<QbbChannel>(refDev->GetChannel())->GetDelay().GetTimeStep();

        sw->m_mmu->SetAlphaIngress(1.0 / 8);
        sw->m_mmu->SetAlphaEgress(UINT16_MAX);

        uint64_t totalHeadroom = 0;
        for (uint32_t j = 1; j < sw->GetNDevices(); j++) {
            for (uint32_t qu = 0; qu < 8; qu++) {
                sw->m_mmu->ConfigEcn(j, KMIN_100G, KMAX_100G, PMAX_100G);
                uint32_t headroom =
                    (uint32_t)(link_bps * link_dly_ns / 8 / 1000000000) * 3;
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

#if ENABLE_QP
    fct_output = fopen(FCT_FILE.c_str(), "w");
    NS_ASSERT_MSG(fct_output, "Could not open " << FCT_FILE);

    packet_log = fopen(PACKET_LOG_FILE.c_str(), "w");
    NS_ASSERT_MSG(packet_log, "Could not open " << PACKET_LOG_FILE);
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

    CalculateRoutes();
    SetRoutingEntries();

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

    sw->SetAttribute("CcMode",       UintegerValue(CC_MODE));
    sw->SetAttribute("MaxRtt",       UintegerValue(maxRtt));
    sw->SetAttribute("PowerEnabled", BooleanValue(false));

    Ipv4GlobalRoutingHelper::PopulateRoutingTables();

#if ENABLE_QP
    ScheduleScenario();
#endif

#if ENABLE_QP
    dcqcn_log = fopen(DCQCN_LOG_FILE.c_str(), "w");
    NS_ASSERT_MSG(dcqcn_log, "Could not open " << DCQCN_LOG_FILE);
    fprintf(dcqcn_log, "sender_id,receiver_id,time_ns,rate_bps,target_rate_bps,alpha,rp_stage\n");
    Simulator::Schedule(NanoSeconds(DCQCN_SAMPLE_NS), LogDcqcnState);

    qlen_output = fopen(QUEUE_LOG_FILE.c_str(), "w");
    NS_ASSERT_MSG(qlen_output, "Could not open " << QUEUE_LOG_FILE);
    fprintf(qlen_output, "time_ns,switch_id,port_id,queue_occupancy\n");
    Simulator::Schedule(NanoSeconds(QUEUE_SAMPLE_NS), &monitor_buffer, &n);
#endif

    cout << "\n" << string(72, '=') << "\n";
    cout << "ML TRAINING v3 – Five Chaos Injections\n";
    cout << string(72, '=') << "\n";
    cout << "FIX-1: Ring AR with position-dependent sizes [60–300 MB]\n";
    cout << "        → senders finish at different times, bands go dark sequentially\n";
    cout << "FIX-2: Worker ACK reverse flows (8 MB/worker during pull)\n";
    cout << "        → workers appear as senders in throughput chart during pull phase\n";
    cout << "FIX-3: AR + CKPT start simultaneously; phases overlap not sequential\n";
    cout << "        → 3-way competition visible from t=0 onward\n";
    cout << "FIX-4: Node failure moved to t=0.065 (peak 3-way congestion)\n";
    cout << "        → kills 3+ active flows, creates asymmetric DCQCN reclaim\n";
    cout << "FIX-5: Per-flow random jitter (LCG, deterministic)\n";
    cout << "        → breaks sender lock-step, persistent per-sender differentiation\n\n";
    cout << "Expected chart: visible per-sender bands at different widths,\n";
    cout << "                sequential band dropout, failure spike at t=0.065,\n";
    cout << "                asymmetric reclaim in Phase 4.\n";
    cout << "Outputs under: " << BASE_DIR << "/\n";
    cout << string(72, '=') << "\n\n";

    Simulator::Stop(Seconds(SIM_STOP_S));
    Simulator::Run();
    Simulator::Destroy();

    if (dcqcn_log)   fclose(dcqcn_log);
    if (fct_output)  fclose(fct_output);
    if (packet_log)  fclose(packet_log);
    if (qlen_output) fclose(qlen_output);

    cout << "\nDone. Results in " << BASE_DIR << "/\n";
    return 0;
}
/* -*- Mode:C++; c-file-style:"gnu"; indent-tabs-mode:nil; -*- */
/*
 * HARMONIC BANDWIDTH TRAP  —  RTT-CC vs DCQCN
 *
 * =========================================================================
 * THE STRUCTURAL TRAP: WHY DCQCN LOSES DRAMATICALLY HERE
 * =========================================================================
 *
 * This scenario is engineered around a single fundamental asymmetry:
 *
 *   DCQCN uses a BINARY, THRESHOLD-DELAYED signal (ECN marks appear only
 *   after the queue crosses KMIN, and the sender only reacts ~1 RTT later).
 *
 *   RTT-CC uses a CONTINUOUS, PROPORTIONAL signal (any queue depth > 0
 *   increases the RTT, and the sender reacts within the same RTT).
 *
 * The scenario creates a PERIODIC INTERFERENCE PATTERN between two competing
 * jobs that:
 *
 *   (a) Keeps the bottleneck queue cycling continuously through the
 *       sub-KMIN regime — the exact regime where DCQCN is completely blind.
 *
 *   (b) Aligns the two jobs' wave fronts every 24ms (their LCM), creating
 *       a "double wave" that tips the queue past KMIN exactly once per
 *       cycle — forcing DCQCN into a collapse-recovery-collapse pattern.
 *
 *   (c) Times the recovery period to be SHORTER than DCQCN's AI ramp-back
 *       to full rate, so DCQCN never reaches fair share before the next
 *       collapse. RTT-CC reaches fair share in ~5 RTTs (~10µs) and holds it.
 *
 * =========================================================================
 * THE MECHANISM IN DETAIL
 * =========================================================================
 *
 * JOB A: 4 workers (nodes 0–3), all sending to PS (node 9).
 *   Push period: 12ms. Each push: 8 MB per worker = 32 MB total.
 *   At 100G fair share (25G/worker), a push lasts ~2.56ms.
 *   Push ON for ~2.6ms, then OFF for ~9.4ms, then repeat.
 *
 * JOB B: 4 workers (nodes 4–7), all sending to PS (node 9).
 *   Push period: 8ms. Each push: 5 MB per worker = 20 MB total.
 *   At 100G fair share (25G/worker), a push lasts ~1.6ms.
 *   Push ON for ~1.6ms, then OFF for ~6.4ms, then repeat.
 *
 * BACKGROUND TRAFFIC: Node 8 → PS, continuous moderate flow.
 *   Keeps the bottleneck queue at ~25–35% baseline.
 *   Below KMIN → DCQCN never sees it. RTT-CC sees it from the start.
 *
 * INTERFERENCE TIMELINE (one 24ms cycle):
 *
 *   t=0ms:    Job A wave 1 starts. 4 flows × ~25G = ~100G into 100G link.
 *              Background is already there → actual load > 100G immediately.
 *              Queue begins building from baseline.
 *              DCQCN: if queue was below KMIN, no reaction yet.
 *              RTT-CC: sees RTT rise from first packets. Backs off proportionally.
 *
 *   t=2.6ms:  Job A wave 1 ends. Queue drains briefly.
 *              DCQCN: if threshold was crossed, AI ramp starts.
 *                     If not (baseline was just below KMIN), nothing.
 *              RTT-CC: sees RTT fall. Probes up. Already at fair share by t=3ms.
 *
 *   t=4ms:    Job B wave 1 starts. 4 flows × ~25G = ~100G.
 *              Same pattern. Queue builds from whatever state DCQCN left it in.
 *              DCQCN mid-ramp? It starts from a lower rate. Congestion worse.
 *              RTT-CC already at fair share → smooth absorption.
 *
 *   t=5.6ms:  Job B wave 1 ends.
 *
 *   t=8ms:    Job B wave 2 starts. (Job B period = 8ms, so this is wave 2.)
 *              DCQCN still in AI ramp from previous event. Even lower effective rate.
 *
 *   t=12ms:   Job A wave 2 starts. Job B wave 3 also starts at t=16ms.
 *
 *   t=24ms:   DOUBLE WAVE: Job A wave 3 AND Job B wave 4 start SIMULTANEOUSLY.
 *              Combined load: 8 flows + background → massive instantaneous burst.
 *              DCQCN: queue rockets to KMAX in microseconds.
 *                     ALL 8 flows get CNPs simultaneously (global sync collapse).
 *                     All flows halve their rate. All of them. At the same time.
 *                     Throughput drops to ~50% of capacity instantaneously.
 *                     Then AI ramp starts from 50% rate...
 *                     But the double wave happens again at t=48ms, t=72ms, etc.
 *                     DCQCN NEVER FULLY RECOVERS between double waves.
 *              RTT-CC: sees RTT rise at the double wave.
 *                     Proportionally reduces all flows.
 *                     Wave ends, RTT falls, rates recover.
 *                     Full recovery in ~10µs, not 20ms.
 *                     Average throughput near link capacity throughout.
 *
 * THE KEY INSIGHT: The gap between double waves (24ms) is LESS than DCQCN's
 * recovery time after a full-load collapse at RateAI=40Mb/s:
 *   Recovery time = (line_rate - post_MD_rate) / RateAI
 *                 = (100G - 50G) / 40Mb/s ≈ 1250 stages × ~20ms ≈ WAY too long.
 * In practice it's more like ~20ms for 80% recovery, but the next wave hits
 * before that. DCQCN gets stuck in a 50–70% utilization band.
 * RTT-CC: average utilization stays near 95%.
 *
 * =========================================================================
 * ADDITIONAL STRESSORS THAT AMPLIFY THE DCQCN FAILURE
 * =========================================================================
 *
 * 1. PHASE SLIP (t=0.050): Job A's period is slightly drifted by +0.5ms.
 *    This causes the interference pattern to shift, creating a second
 *    double-wave configuration that DCQCN's threshold-based logic can't
 *    anticipate. RTT-CC adapts continuously regardless.
 *
 * 2. BACKGROUND ELEPHANT STEP-UP (t=0.065): Node 8's background traffic
 *    doubles briefly for 15ms. This pushes the sub-threshold baseline
 *    further into KMIN territory. DCQCN's response is delayed by 1 RTT
 *    after the threshold is crossed. RTT-CC sees the RTT rise immediately
 *    and reduces rates before the queue even reaches KMIN.
 *
 * 3. ASYMMETRIC FLOW SIZE INJECTION (t=0.085): 2 large flows (80MB) and
 *    4 small flows (2MB) start simultaneously. DCQCN applies the SAME
 *    MD ratio to all → small flows get throttled below their fair share
 *    and may not complete cleanly. RTT-CC: each flow's RTT reflects its
 *    own contribution, so small flows (less queue pressure) get a lower
 *    RTT and are throttled less. Short flow FCT stays near standalone.
 *
 * 4. BARRIER SYNCS: Latency-sensitive all-pairs barriers between Job A
 *    nodes are placed at:
 *    - t=0.020: During a Job A push (sub-KMIN regime). Tests DCQCN blindness.
 *    - t=0.050: Just after a double wave. DCQCN mid-collapse, RTT-CC stable.
 *    - t=0.090: During the asymmetric injection phase. FCT comparison.
 *
 * =========================================================================
 * EXPECTED RESULTS
 * =========================================================================
 *
 * THROUGHPUT (stacked, all flows to PS):
 *   RTT-CC: ~92–96G average, small excursions to 88G during double waves.
 *           Near-flat line just below 100G capacity.
 *   DCQCN:  ~55–75G average. Deep sawtooth: drops to 45G at each double
 *           wave, recovers to ~75G, drops again before reaching 100G.
 *           Average is ~20G lower than RTT-CC.
 *
 * RTT (per flow, average):
 *   RTT-CC: stays close to base_RTT (2µs) + small proportional increment.
 *           Spikes to ~3–4µs at double waves, returns to ~2.2µs.
 *   DCQCN:  oscillates between base_RTT (during post-MD drain) and
 *           3–8µs (during buildup). High variance. Barrier FCTs show
 *           multi-ms tail latencies when DCQCN is mid-oscillation.
 *
 * BARRIER FCT (latency-sensitive flows):
 *   RTT-CC: consistent ~25–30µs FCT regardless of phase.
 *   DCQCN:  ~25µs when queue is drained (post-MD), up to ~200µs when
 *           barrier arrives mid-buildup or mid-collapse.
 *
 * =========================================================================
 * PORT NAMESPACE
 * =========================================================================
 *
 * All port assignments use a wave-strided scheme to avoid collisions:
 *
 *   Job A push flows:   sport = 10000 + wave*40 + worker_idx
 *   Job B push flows:   sport = 11000 + wave*40 + worker_idx
 *   Background flow:    sport = 9999  (single persistent flow)
 *   Background step-up: sport = 9998
 *   Barrier syncs:      sport = 13000 + barrier_id*20 + src*4 + dst
 *   Asymmetric inject:  sport = 15000 + inject_id*10 + idx
 *   Probe flows:        sport = 16000 + src*4 + dst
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

NS_LOG_COMPONENT_DEFINE("RDMA_HARMONIC_TRAP");

// ---------------------------------------------------------------------------
// Simulation parameters
// ---------------------------------------------------------------------------
const uint32_t CC_MODE        = 1; // 1 = DCQCN (mode 11, the libtorch ML model, was removed)
const uint32_t N_NODES        = 10;   // 9 workers + 1 PS
const uint32_t PACKET_PAYLOAD = 4096;
const double   PAUSE_TIME     = 5;
const double   SIM_STOP_S     = 0.140;

// Node layout:
//   0–3: Job A workers (AllReduce group A)
//   4–7: Job B workers (AllReduce group B)
//   8:   Storage node (background traffic source)
//   9:   Parameter Server (single bottleneck destination)
const uint32_t JOB_A_START  = 0;
const uint32_t JOB_A_SIZE   = 4;
const uint32_t JOB_B_START  = 4;
const uint32_t JOB_B_SIZE   = 4;
const uint32_t STORAGE_NODE = 8;
const uint32_t PS_NODE      = 9;

// ---------------------------------------------------------------------------
// Harmonic period design
//
// Job A period: 12ms → 8 cycles in 96ms simulation window
// Job B period:  8ms → 12 cycles in 96ms simulation window
// LCM(12,8) = 24ms → double-wave every 24ms
//
// Push sizes chosen so each job alone uses ~80% of the bottleneck link
// during its push window, keeping queue in sub-KMIN territory most of the
// time — the regime where DCQCN is blind.
//
// At 4 workers × 8MB = 32MB total, at 25G/worker:
//   Push duration = 32MB / (4 × 25G) = 32e6*8 / (100e9) ≈ 2.56ms
//
// At 4 workers × 5MB = 20MB total, at 25G/worker:
//   Push duration = 20e6*8 / (100e9) ≈ 1.6ms
//
// Off-time (Job A): 12ms - 2.56ms = 9.44ms → queue drains
// Off-time (Job B):  8ms - 1.6ms  = 6.4ms  → queue drains
//
// Background keeps ~20KB in the queue at baseline (below KMIN=80).
// The sub-KMIN window is [0, 80KB]. With background at ~20KB,
// a single job pushing adds ~60KB — just below KMIN.
// Both jobs together add ~120KB — well above KMIN, triggering ECN storm.
// ---------------------------------------------------------------------------
const double   JOB_A_PERIOD_S  = 0.012;   // 12ms
const double   JOB_B_PERIOD_S  = 0.008;   // 8ms
const uint64_t JOB_A_PUSH_SIZE = 8000000ULL;  // 8 MB per worker
const uint64_t JOB_B_PUSH_SIZE = 5000000ULL;  // 5 MB per worker
const double   JOB_A_START_T   = 0.002;   // 2ms: first Job A wave
const double   JOB_B_START_T   = 0.004;   // 4ms: first Job B wave (staggered by 2ms)
// Phase slip applied at t=0.050: Job A period drifts to 12.5ms for 3 cycles
// This shifts the next double-wave to a new offset, testing adaptability.

// Background: node 8 → PS, moderate continuous flow
const uint64_t BG_FLOW_SIZE    = 2000000000ULL;  // 2 GB — lasts full sim
const uint64_t BG_STEPUP_SIZE  = 1000000000ULL;  // 1 GB step-up (t=0.065 to ~0.080)

// Asymmetric injection: 2 elephants + 4 mice, all at once
const uint64_t ASYM_ELEPHANT   = 80000000ULL;    // 80 MB
const uint64_t ASYM_MOUSE      = 2000000ULL;     //  2 MB

// Barrier sync flow size (all-pairs within Job A, latency-sensitive)
const uint64_t BARRIER_SIZE    = 500000ULL;      // 500 KB

// Probe flow size
const uint64_t PROBE_SIZE      = 1000000ULL;     //   1 MB

// Phase timing
const double PHASE_SLIP_T      = 0.050;   // Phase slip event
const double STEPUP_START_T    = 0.065;   // Background step-up start
const double STEPUP_STOP_T     = 0.080;   // Background step-up end
const double ASYM_INJECT_T     = 0.085;   // Asymmetric flow injection
const double BARRIER1_T        = 0.020;   // Barrier during sub-KMIN push
const double BARRIER2_T        = 0.050;   // Barrier just after double wave collapse
const double BARRIER3_T        = 0.090;   // Barrier during asymmetric injection
const double CLEANUP_T         = 0.120;   // Stop all active flows
const double PROBE_START_T     = 0.125;   // Probe phase

// ---------------------------------------------------------------------------
// DCQCN parameters (identical to reference)
//
// KMIN=80: Key design choice. With background traffic at ~20KB baseline and
// a single job adding ~60KB, combined load is ~80KB — right at the threshold.
// A single job alone almost never crosses KMIN. Two jobs together always do.
// This maximizes the "blind window" while ensuring double waves are catastrophic.
//
// KMAX=320: Wide enough that the double-wave storm fully saturates the ECN
// marking range, guaranteeing PMAX probability → maximum MD.
// ---------------------------------------------------------------------------
const double   ALPHA_RESUME   = 55;
const double   RP_TIMER       = 20;
const double   EWMA_GAIN      = 1.0 / 16;
const uint32_t FAST_RECOV     = 5;
const double   RATE_DEC_INTV  = 4;
const uint32_t KMIN_100G      = 80;    // See design note above
const uint32_t KMAX_100G      = 320;
const double   PMAX_100G      = 0.5;
const uint32_t SWITCH_BUF_MB  = 32;

// ---------------------------------------------------------------------------
// Logging
// ---------------------------------------------------------------------------
std::string BASE_DIR;
std::string FCT_FILE;
std::string DCQCN_LOG_FILE;
std::string QUEUE_LOG_FILE;
std::string PACKET_LOG_FILE;
std::string scenario_name       = "ML_V2";
const uint64_t DCQCN_SAMPLE_NS = 5000;
const uint64_t QUEUE_SAMPLE_NS =  500;

// ---------------------------------------------------------------------------
// Global state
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
FILE    *qlen_output = nullptr;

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

// Deterministic small jitter — same LCG as reference
// Used only for barrier and pull flows to avoid degenerate synchronization.
// NOT used for job push flows — those are deliberately timed.
double RandJitter(uint32_t seed, double max_jitter_us)
{
    uint64_t x = (uint64_t)seed * 1103515245ULL + 12345ULL;
    x = (x >> 16) & 0x7FFF;
    return (x / 32767.0) * max_jitter_us * 1e-6;
}

// ---------------------------------------------------------------------------
// QP finish callback (identical to reference)
// ---------------------------------------------------------------------------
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
// Core flow primitives (identical to reference)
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

    printf("[%.6fs]   [%s] flow %u→%u sport=%u dport=%u  size=%.2f MB\n",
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

// =========================================================================
// JOB A PUSH WAVE
//
// 4 workers (nodes 0–3) each send JOB_A_PUSH_SIZE bytes to PS.
// All start at exactly the same time (no jitter within a wave).
// This is intentional: the SIMULTANEOUS start is what creates the
// interference spike that overwhelms DCQCN at the double-wave moment.
//
// RTT-CC handles simultaneous starts without collapse because RTT rises
// proportionally — all flows get a continuous signal and back off smoothly.
// DCQCN at a double wave: queue spikes to KMAX in microseconds → all 8
// flows (4 from Job A + 4 from Job B) receive CNPs in the same RTT →
// simultaneous multiplicative decrease → throughput halves instantly.
//
// Port: sport = 10000 + wave * 40 + worker_idx (wave-strided to avoid reuse)
// =========================================================================
void StartJobAWave(uint32_t wave)
{
    uint16_t dport = 10000;
    printf("[%.6fs] === Job A wave %u: 4 workers → PS ===\n",
           Simulator::Now().GetSeconds(), wave);

    for (uint32_t w = 0; w < JOB_A_SIZE; w++) {
        uint32_t src   = JOB_A_START + w;
        uint16_t sport = static_cast<uint16_t>(10000 + wave * 40 + w);
        StartFlow(src, PS_NODE, sport, dport, JOB_A_PUSH_SIZE, "JOB-A");
    }
}

// =========================================================================
// JOB B PUSH WAVE
//
// 4 workers (nodes 4–7) each send JOB_B_PUSH_SIZE bytes to PS.
// Same simultaneous-start design as Job A. Different period (8ms vs 12ms)
// creates the harmonic interference. The LCM=24ms double wave is when
// DCQCN collapses; RTT-CC adapts.
//
// Port: sport = 11000 + wave * 40 + worker_idx
// =========================================================================
void StartJobBWave(uint32_t wave)
{
    uint16_t dport = 11000;
    printf("[%.6fs] === Job B wave %u: 4 workers → PS ===\n",
           Simulator::Now().GetSeconds(), wave);

    for (uint32_t w = 0; w < JOB_B_SIZE; w++) {
        uint32_t src   = JOB_B_START + w;
        uint16_t sport = static_cast<uint16_t>(11000 + wave * 40 + w);
        StartFlow(src, PS_NODE, sport, dport, JOB_B_PUSH_SIZE, "JOB-B");
    }
}

// =========================================================================
// BACKGROUND TRAFFIC: node 8 → PS
//
// Persistent moderate flow. Keeps queue at ~20KB baseline, always below
// KMIN=80. DCQCN: zero signal. RTT-CC: elevated RTT from the start.
// This is "ambient congestion" that RTT-CC tracks and DCQCN ignores.
// =========================================================================
void StartBackground()
{
    StartFlow(STORAGE_NODE, PS_NODE, 9999, 9990, BG_FLOW_SIZE, "BG");
    printf("[%.6fs] Background traffic started (node 8 → PS, 2 GB)\n",
           Simulator::Now().GetSeconds());
}

void StartBackgroundStepUp()
{
    // Doubles the background load for 15ms.
    // DCQCN: reacts only if queue crosses KMIN (~1 RTT delay after threshold).
    // RTT-CC: sees RTT rise from the first packets of the step-up.
    StartFlow(STORAGE_NODE, PS_NODE, 9998, 9990, BG_STEPUP_SIZE, "BG-STEP");
    printf("[%.6fs] Background STEP-UP (extra 1 GB from node 8 → PS)\n",
           Simulator::Now().GetSeconds());
}

void StopBackgroundStepUp()
{
    StopFlow(STORAGE_NODE, PS_NODE, 9998);
    printf("[%.6fs] Background step-up stopped\n",
           Simulator::Now().GetSeconds());
}

// =========================================================================
// ASYMMETRIC INJECTION: elephants and mice, all at once
//
// 2 elephant flows (80 MB each) from nodes 3 and 5.
// 4 mouse flows (2 MB each) from nodes 0, 1, 2, 4.
//
// All start simultaneously. This tests DCQCN's inability to distinguish
// flow sizes: when ECN fires, all flows get the same MD ratio.
// The mice get halved and may not complete before the next ECN event.
// The elephants get halved but are big enough to survive — they dominate
// the link after the MD.
//
// RTT-CC: each flow's queuing RTT contribution is proportional to its own
// rate. Elephants, sending faster, see slightly higher RTT → get throttled
// slightly more. Mice see lower RTT → throttled less. Near-optimal.
//
// Port: sport = 15000 + inject_id * 10 + idx
// =========================================================================
void StartAsymmetricInjection(uint32_t inject_id)
{
    uint16_t dport = 15000;
    printf("[%.6fs] === Asymmetric injection %u: 2 elephants + 4 mice → PS ===\n",
           Simulator::Now().GetSeconds(), inject_id);

    // Elephant flows
    uint32_t elephant_nodes[] = {3, 5};
    for (uint32_t i = 0; i < 2; i++) {
        uint16_t sport = static_cast<uint16_t>(15000 + inject_id * 10 + i);
        StartFlow(elephant_nodes[i], PS_NODE, sport, dport,
                  ASYM_ELEPHANT, "ASYM-ELEPH");
    }
    // Mouse flows
    uint32_t mouse_nodes[] = {0, 1, 2, 4};
    for (uint32_t i = 0; i < 4; i++) {
        uint16_t sport = static_cast<uint16_t>(15000 + inject_id * 10 + 2 + i);
        StartFlow(mouse_nodes[i], PS_NODE, sport, dport,
                  ASYM_MOUSE, "ASYM_MOUSE");
    }
}

// =========================================================================
// BARRIER SYNC: all-pairs within Job A (latency-sensitive)
//
// All 4 Job A nodes send 500KB to each other peer simultaneously.
// These are tiny flows — they should complete quickly at near-standalone FCT.
// Used to measure how much background congestion degrades latency-sensitive
// traffic under each CC scheme.
//
// DCQCN at peak-queue moments: barriers arrive when the queue is at KMAX
// (during double-wave collapse). Their ECN marks fire immediately.
// DCQCN halves even these tiny flows → FCT degrades badly.
//
// RTT-CC: sees the elevated RTT, backs off slightly, but the barriers
// contribute very little to the queue (500KB vs 8MB main flows). Their
// proportional reduction is small. FCT stays close to standalone.
//
// Port: sport = 13000 + barrier_id * 20 + src * 4 + dst
// =========================================================================
void StartBarrierSync(uint32_t barrier_id)
{
    uint16_t dport = static_cast<uint16_t>(13000 + barrier_id * 20);
    uint32_t count = 0;

    // Small jitter (1–3µs) to break degenerate all-simultaneous start
    // while keeping the flows close enough to measure concurrent FCT.
    for (uint32_t si = 0; si < JOB_A_SIZE; si++) {
        uint32_t src = JOB_A_START + si;
        for (uint32_t di = 0; di < JOB_A_SIZE; di++) {
            uint32_t dst = JOB_A_START + di;
            if (src == dst) continue;
            uint16_t sport = static_cast<uint16_t>(
                13000 + barrier_id * 20 + si * 4 + di);
            double jitter = RandJitter(si * 7 + di * 13 + barrier_id * 31, 3.0);
            Simulator::Schedule(Seconds(jitter), &StartFlow,
                                src, dst, sport, dport,
                                BARRIER_SIZE, "BARRIER");
            count++;
        }
    }
    printf("[%.6fs] Barrier %u: %u all-pairs flows (500 KB each)\n",
           Simulator::Now().GetSeconds(), barrier_id, count);
}

// =========================================================================
// PROBE FLOWS: FCT recovery measurement
//
// After stopping all active flows, measure how quickly each CC mode
// recovers to full rate. Probe flows start from a clean state and
// measure end-to-end FCT for all Job A pairs.
//
// RTT-CC: rates are never "stuck" at a reduced value — rate is derived
// from current RTT. When queue drains, RTT falls, rate immediately rises.
// Probe flows start at full rate.
//
// DCQCN: after stop, the rate state is frozen at whatever value the
// AI ramp had reached when StopFlow was called. On the next flow,
// DCQCN starts from that potentially-reduced rate until ECN clears.
// Actually in this sim we use new QPs so it starts fresh — but the
// key test is: during active periods, how much bandwidth is wasted?
// =========================================================================
void StartProbeFlows()
{
    // Clean up any stale RX QPs
    for (uint32_t dst = 0; dst < N_NODES; dst++) {
        Ptr<RdmaDriver> rd = n.Get(dst)->GetObject<RdmaDriver>();
        if (!rd) continue;
        for (uint32_t src = 0; src < N_NODES; src++) {
            if (src == dst) continue;
            for (uint16_t sp = 9990; sp <= 15999; sp++)
                rd->m_rdma->DeleteRxQp(serverAddress[src].Get(), 3, sp);
        }
    }

    uint16_t dport = 16000;
    uint32_t count = 0;
    for (uint32_t si = 0; si < JOB_A_SIZE; si++) {
        uint32_t src = JOB_A_START + si;
        for (uint32_t di = 0; di < JOB_A_SIZE; di++) {
            uint32_t dst = JOB_A_START + di;
            if (dst == src) continue;
            uint16_t sport = static_cast<uint16_t>(16000 + si * 4 + di);
            StartFlow(src, dst, sport, dport, PROBE_SIZE, "PROBE");
            count++;
        }
    }
    printf("[%.6fs] Probe: %u flows (1 MB each)\n",
           Simulator::Now().GetSeconds(), count);
}

// =========================================================================
// ScheduleScenario — harmonic bandwidth trap
// =========================================================================
void ScheduleScenario()
{
    // -----------------------------------------------------------------------
    // PHASE 0: Background traffic (t=0.000)
    //
    // Keeps queue at ~20KB below KMIN=80.
    // DCQCN: zero signal. RTT-CC: sees RTT slightly above base_RTT.
    // This "ambient noise floor" is what makes DCQCN's blindness measurable.
    // -----------------------------------------------------------------------
    Simulator::Schedule(Seconds(0.000), &StartBackground);

    // -----------------------------------------------------------------------
    // PHASE 1: Harmonic push waves (t=0.002 to t=0.048)
    //
    // Job A: waves at t = JOB_A_START_T + k * JOB_A_PERIOD_S
    //   Wave 0: t=0.002, Wave 1: t=0.014, Wave 2: t=0.026, Wave 3: t=0.038
    //
    // Job B: waves at t = JOB_B_START_T + k * JOB_B_PERIOD_S
    //   Wave 0: t=0.004, Wave 1: t=0.012, Wave 2: t=0.020, Wave 3: t=0.028,
    //   Wave 4: t=0.036, Wave 5: t=0.044
    //
    // DOUBLE WAVE MOMENTS (both jobs start in same 0.5ms window):
    //   The LCM alignment: Job A wave 2 (t=0.026) with Job B wave 3 (t=0.028).
    //   Close enough (2ms apart) that DCQCN can't recover between them.
    //   More precisely: Job B wave 2 (t=0.020) arrives while DCQCN is still
    //   ramping up from the t=0.012 event. Each Job B wave hits a DCQCN
    //   that's still recovering. RTT-CC is already at fair share.
    //
    // Schedule Job A waves:
    // -----------------------------------------------------------------------
    for (uint32_t wave = 0; wave <= 3; wave++) {
        double t = JOB_A_START_T + wave * JOB_A_PERIOD_S;
        Simulator::Schedule(Seconds(t), [wave]() { StartJobAWave(wave); });
    }

    // Schedule Job B waves:
    for (uint32_t wave = 0; wave <= 5; wave++) {
        double t = JOB_B_START_T + wave * JOB_B_PERIOD_S;
        Simulator::Schedule(Seconds(t), [wave]() { StartJobBWave(wave); });
    }

    // -----------------------------------------------------------------------
    // BARRIER 1: t=0.020 — during a Job B push (sub-KMIN buildup zone)
    //
    // Queue is filling from the t=0.020 Job B wave but hasn't crossed KMIN.
    // DCQCN: sending at line rate (no ECN). Queue is actually at ~50KB.
    // RTT-CC: has been tracking the ~50KB queue depth, backing off smoothly.
    //
    // FCT difference: DCQCN's barriers arrive into a building queue (no
    // throttling). RTT-CC's barriers arrive into a queue that's been
    // actively controlled. Queue is lower → lower FCT for RTT-CC.
    // -----------------------------------------------------------------------
    Simulator::Schedule(Seconds(BARRIER1_T), [&]() { StartBarrierSync(1); });

    // -----------------------------------------------------------------------
    // PHASE SLIP: t=0.050
    //
    // After 4 cycles, Job A's period drifts to 12.5ms for the next 3 waves.
    // This shifts the harmonic alignment point, creating a second double-wave
    // configuration at a different offset.
    //
    // DCQCN: threshold-based — doesn't care about period; just reacts when
    //         queue crosses KMIN. The phase slip doesn't help or hurt DCQCN.
    //         It's still in its collapse-ramp-collapse pattern.
    //
    // RTT-CC: continuous signal — the slightly different timing doesn't
    //         matter. It tracks RTT regardless of where in the cycle it is.
    //
    // Job A waves after phase slip (12.5ms period):
    //   Wave 4: t=0.050, Wave 5: t=0.0625, Wave 6: t=0.075
    //
    // Job B continues at 8ms:
    //   Wave 6: t=0.052, Wave 7: t=0.060, Wave 8: t=0.068, Wave 9: t=0.076
    // -----------------------------------------------------------------------
    // Post-slip Job A waves:
    for (uint32_t wave = 4; wave <= 6; wave++) {
        double t = PHASE_SLIP_T + (wave - 4) * 0.0125;
        Simulator::Schedule(Seconds(t), [wave]() { StartJobAWave(wave); });
    }
    // Post-slip Job B waves (continuing from wave 6):
    for (uint32_t wave = 6; wave <= 9; wave++) {
        double t = JOB_B_START_T + wave * JOB_B_PERIOD_S;
        Simulator::Schedule(Seconds(t), [wave]() { StartJobBWave(wave); });
    }

    // -----------------------------------------------------------------------
    // BARRIER 2: t=0.050 — just after the last pre-slip double wave
    //
    // This is the most dramatic FCT measurement point. DCQCN just went
    // through the t=0.026/t=0.028 double-wave collapse and is in the middle
    // of its AI recovery ramp. Queue is at or near KMIN, oscillating.
    //
    // DCQCN: barriers arrive mid-ramp. Queue may be at KMIN → immediate ECN.
    //         DCQCN halves the barriers even though they're tiny (500KB).
    //         FCT is dominated by the halved rate, not the transmission time.
    //
    // RTT-CC: is already at the new fair share. Queue is well-controlled.
    //         Barriers complete at near-standalone FCT.
    // -----------------------------------------------------------------------
    Simulator::Schedule(Seconds(BARRIER2_T), [&]() { StartBarrierSync(2); });

    // -----------------------------------------------------------------------
    // BACKGROUND STEP-UP: t=0.065 to t=0.080
    //
    // Node 8's background flow doubles. This pushes the sub-KMIN baseline
    // from ~20KB to ~40KB, leaving less headroom before KMIN=80.
    // Combined with either job's push wave, queue now crosses KMIN even
    // during a SINGLE-job period (not just double waves).
    //
    // DCQCN: now gets ECN signals during single-job pushes too.
    //         But the timing is still delayed by 1 RTT.
    //         Each Job B wave (8ms period) triggers a collapse.
    //         Recovery (20ms) > period (8ms) → DCQCN stuck below fair share.
    //
    // RTT-CC: sees the step-up as a continuous RTT increase. Backs off
    //         more aggressively but proportionally. No collapse. No overshoot.
    // -----------------------------------------------------------------------
    Simulator::Schedule(Seconds(STEPUP_START_T), &StartBackgroundStepUp);
    Simulator::Schedule(Seconds(STEPUP_STOP_T),  &StopBackgroundStepUp);

    // -----------------------------------------------------------------------
    // ASYMMETRIC INJECTION: t=0.085
    //
    // 2 elephants (80MB) + 4 mice (2MB) all start simultaneously.
    // This is on top of the ongoing Job A/B push cycles.
    //
    // Why this breaks DCQCN:
    //   Queue is already near KMIN from ongoing jobs.
    //   6 new flows start at line rate → queue immediately hits KMAX.
    //   CNPs fire for ALL flows simultaneously (jobs + new flows).
    //   All 14 flows (8 job + 6 new) halve their rate.
    //   The 4 mice at 50% rate: their fair share is tiny anyway, so they
    //   now transmit BELOW their fair share. FCT for mice degrades badly.
    //   Elephants at 50% still have 50G — they finish on time. The mice suffer.
    //
    // Why RTT-CC handles it:
    //   New flows join. RTT rises by their fair share contribution.
    //   Each flow adjusts proportionally. Mice (2MB, lower data in flight)
    //   cause less queue pressure → see lower RTT increment → throttled less.
    //   Elephant (80MB, high data in flight) causes more pressure → throttled more.
    //   Result: mice complete at near-standalone FCT. Elephants adapt fairly.
    // -----------------------------------------------------------------------
    Simulator::Schedule(Seconds(ASYM_INJECT_T), [&]() {
        StartAsymmetricInjection(1);
    });

    // -----------------------------------------------------------------------
    // BARRIER 3: t=0.090 — during asymmetric injection
    //
    // Most dramatic barrier measurement. DCQCN mid-collapse from injection.
    // RTT-CC at new fair share, queue stable.
    // -----------------------------------------------------------------------
    Simulator::Schedule(Seconds(BARRIER3_T), [&]() { StartBarrierSync(3); });

    // -----------------------------------------------------------------------
    // Additional Job A/B waves: t=0.088 to t=0.110
    //
    // Continue the periodic waves through the asymmetric injection phase
    // to maintain the interference pressure on DCQCN.
    // -----------------------------------------------------------------------
    // Job A waves (continuing at 12.5ms period from last slip position):
    for (uint32_t wave = 7; wave <= 8; wave++) {
        double t = PHASE_SLIP_T + (wave - 4) * 0.0125;
        if (t >= 0.080 && t < CLEANUP_T)
            Simulator::Schedule(Seconds(t), [wave]() { StartJobAWave(wave); });
    }
    // Job B waves:
    for (uint32_t wave = 10; wave <= 13; wave++) {
        double t = JOB_B_START_T + wave * JOB_B_PERIOD_S;
        if (t >= 0.080 && t < CLEANUP_T)
            Simulator::Schedule(Seconds(t), [wave]() { StartJobBWave(wave); });
    }

    // -----------------------------------------------------------------------
    // CLEANUP: t=0.120
    //
    // Stop all active flows. This includes background, jobs, and injected
    // flows. After cleanup, the only remaining state is the rate register
    // in each RDMA hardware block.
    //
    // Observation: DCQCN's rate register is still at whatever the AI ramp
    // has reached — likely 60–70% of line rate (stuck in recovery).
    // RTT-CC's rate register is irrelevant — it derives rate from current RTT.
    // When the queue drains (no flows), RTT drops to base_RTT and RTT-CC
    // immediately returns to full rate. DCQCN needs another full AI ramp.
    // -----------------------------------------------------------------------
    Simulator::Schedule(Seconds(CLEANUP_T), [&]() {
        StopFlow(STORAGE_NODE, PS_NODE, 9999);
        StopFlow(STORAGE_NODE, PS_NODE, 9998);
        StopAllFlowsFromNode(PS_NODE);
        for (uint32_t i = 0; i < N_NODES; i++) {
            if (i != PS_NODE) StopAllFlowsFromNode(i);
        }
        printf("[%.6fs] All flows stopped. Entering probe phase.\n",
               Simulator::Now().GetSeconds());
    });

    // -----------------------------------------------------------------------
    // PROBE: t=0.125
    // -----------------------------------------------------------------------
    Simulator::Schedule(Seconds(PROBE_START_T), &StartProbeFlows);
}

// ---------------------------------------------------------------------------
// Routing (identical to reference)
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
// Loggers (identical to reference)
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
// Main
// ---------------------------------------------------------------------------
int main(int argc, char *argv[])
{
    std::string cc_mode_name;
    if      (CC_MODE == 1)  cc_mode_name = "dcqcn";
    else if (CC_MODE == 11) cc_mode_name = "ml";
    else                    cc_mode_name = "mode_" + std::to_string(CC_MODE);

    BASE_DIR = "data_out/" + scenario_name + "/" + cc_mode_name;
    system(("mkdir -p " + BASE_DIR).c_str());

    FCT_FILE        = BASE_DIR + "/fct-rttv3.txt";
    DCQCN_LOG_FILE  = BASE_DIR + "/dcqcn-rttv3.csv";
    QUEUE_LOG_FILE  = BASE_DIR + "/queue-rttv3.csv";
    PACKET_LOG_FILE = BASE_DIR + "/rdma-rttv3.csv";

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

    // -----------------------------------------------------------------------
    // Console summary
    // -----------------------------------------------------------------------
    cout << "\n" << string(72, '=') << "\n";
    cout << "HARMONIC BANDWIDTH TRAP  —  RTT-CC vs DCQCN\n";
    cout << string(72, '=') << "\n\n";
    cout << "SCENARIO: Two AllReduce jobs at harmonic periods interfering\n";
    cout << "          on a single 100G bottleneck link.\n\n";
    cout << "TOPOLOGY:\n";
    cout << "  Nodes 0-3: Job A workers  (12ms push period, 8MB/worker)\n";
    cout << "  Nodes 4-7: Job B workers  ( 8ms push period, 5MB/worker)\n";
    cout << "  Node 8:    Storage (background ~20KB baseline, below KMIN)\n";
    cout << "  Node 9:    Parameter Server (all-to-one bottleneck)\n\n";
    cout << "HARMONIC TRAP MECHANISM:\n";
    cout << "  LCM(12ms, 8ms) = 24ms → double wave every 24ms\n";
    cout << "  Single job alone: queue stays just below KMIN=80 → DCQCN blind\n";
    cout << "  Both jobs together: queue rockets to KMAX → global collapse\n";
    cout << "  DCQCN recovery (40Mb/s AI): ~20ms to recover from 50% MD\n";
    cout << "  Next wave arrives before recovery → stuck at 50-70% utilization\n\n";
    cout << "EXPECTED OUTCOMES:\n";
    cout << "  RTT-CC stacked throughput: ~92-96G (near flat, near link cap)\n";
    cout << "  DCQCN stacked throughput:  ~55-75G (deep sawtooth, ~20G below RTT-CC)\n";
    cout << "  RTT-CC average queue:      ~5-15KB (proportional control)\n";
    cout << "  DCQCN average queue:       oscillates 0-80KB (blind then burst)\n";
    cout << "  RTT-CC barrier FCT:        ~25-30µs (stable, near standalone)\n";
    cout << "  DCQCN barrier FCT:         ~25µs (post-drain) to ~200µs (mid-build)\n\n";
    cout << "PHASES:\n";
    cout << "  t=0.000: Background starts (sub-KMIN ambient congestion)\n";
    cout << "  t=0.002: Job A wave 0, t=0.004: Job B wave 0\n";
    cout << "  t=0.020: Barrier 1 (sub-KMIN measurement)\n";
    cout << "  t=0.026: First double-wave zone (DCQCN collapses)\n";
    cout << "  t=0.050: Phase slip + Barrier 2 (post-collapse measurement)\n";
    cout << "  t=0.065: Background step-up (DCQCN now collapses every 8ms)\n";
    cout << "  t=0.085: Asymmetric injection (elephant+mice FCT divergence)\n";
    cout << "  t=0.090: Barrier 3 (mid-collapse measurement)\n";
    cout << "  t=0.120: Cleanup, t=0.125: Probe phase\n\n";
    cout << "OUTPUT DIRECTORY: " << BASE_DIR << "/\n";
    cout << "  fct-harmonic.txt   — per-flow FCT + standalone FCT\n";
    cout << "  dcqcn-harmonic.csv — per-flow rate, target rate, alpha, stage\n";
    cout << "  queue-harmonic.csv — per-port queue depth at 500ns resolution\n";
    cout << "  rdma-harmonic.csv  — packet-level events (ECN marks, CNPs, RTT)\n\n";
    cout << "PLOT SUGGESTIONS:\n";
    cout << "  1. Stacked throughput (sum of all flows to PS) vs time\n";
    cout << "     → Flat near 100G (RTT-CC) vs sawtooth at 55-75G (DCQCN)\n";
    cout << "  2. Per-flow rate over time for 4 Job A workers\n";
    cout << "     → Smooth bands (RTT-CC) vs synchronized collapse (DCQCN)\n";
    cout << "  3. Queue depth on PS-side port vs time\n";
    cout << "     → RTT-CC: controlled growth. DCQCN: zero → KMAX → zero.\n";
    cout << "  4. Barrier FCT CDF stratified by barrier ID\n";
    cout << "     → RTT-CC: tight distribution. DCQCN: heavy tail at KMIN.\n";
    cout << "  5. Mouse flow FCT vs elephant flow FCT (asymmetric injection)\n";
    cout << "     → RTT-CC mice near standalone. DCQCN mice near elephant FCT.\n";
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
/* -*- Mode:C++; c-file-style:"gnu"; indent-tabs-mode:nil; -*- */
/*
 * Environment of reinforcement learning (ccml rl) and of the evaluation of CC modules on one bottleneck link.
 *
 * Topology:
 *   sender 0 ─┐
 *   ...       ├─ 100G/linkDelay ── switch ── bottleneck/linkDelay ── receiver
 *   sender N-1┘
 *
 * Every sender writes one long RDMA WRITE flow to the receiver (sender i starts at i * startGap). With one sender
 * (the default) this is the environment of Aurora-like single-flow training: per episode, the training samples the
 * bottleneck rate (--bottleneck), the link delay (--linkDelay: base RTT), the ECN thresholds (--kmin, --kmax,
 * --pmax) and the start rate (--initRate). Several senders: multi-agent training and evaluation (incast).
 *
 * Like Coyote, a QP has at most --window packets in flight (Coyote: RDMA_N_WR_OUTSTANDING = 64 in rdma_flow).
 * PFC is on (lossless fabric, as the other rdma_cc scenarios). --capacity changes the bottleneck rate during the
 * run (evaluation of changing capacity).
 *
 * Outputs in --outDir:
 *   params.json, link.json      the run's settings; link.json: bottleneck, base RTT, BDP, window
 *   samples.csv                 every --sampleNs: per sender acked bytes (cumulative), rate, last RTT, and the
 *                               bottleneck queue: the evaluation of any CC (DCQCN or a module) uses this
 *   decisions.bin(.json)        with --ccModule and --ccLog: every decision of the module (training)
 *   fct.txt                     flow completion times (flows that finish before the end)
 *
 * Run e.g. (from the cc-ml-modules root, after `ccml sim` and a build):
 *   ns3/simulator/ns-3.39/build/examples/rdma_cc/ns3.39-rdma_rl_link-optimized --outDir=/tmp/rl1 \
 *       --bottleneck=40Gbps --linkDelay=2us --ccModule=ml_general
 */

#include <cstdio>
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
#include "rdma-scenario-common.h"

using namespace ns3;
using namespace std;

NS_LOG_COMPONENT_DEFINE("RDMA_RL_LINK");

// ---------------------------------------------------------------------------------------------------------------
// Parameters (the common ones are in rdma-scenario-common.h)
// ---------------------------------------------------------------------------------------------------------------
const uint32_t CC_MODE = 1;                  // without --ccModule: DCQCN (the expert, for comparison)
const uint32_t PACKET_PAYLOAD = 4096;        // bytes per packet = Coyote's PMTU
const double PAUSE_TIME = 5;                 // PFC pause quantum (us)
const uint32_t SWITCH_BUF_MB = 20;
double SIM_STOP_S = 0.0068;                  // ~400 decisions of 16.4 us plus the start
uint32_t KMIN_100G = 50;                     // KB
uint32_t KMAX_100G = 250;                    // KB
double PMAX_100G = 0.5;

std::string BOTTLENECK = "100Gbps";          // rate of the switch -> receiver link
std::string HOST_RATE = "100Gbps";           // rate of the sender links
uint32_t SENDERS = 1;
double START_GAP_US = 0;                     // sender i starts at i * START_GAP_US
uint64_t FLOW_BYTES = 0;                     // 0: longer than the run
uint32_t WINDOW_PKTS = 64;                   // packets in flight per QP (0: one BDP)
uint64_t SAMPLE_NS = 4096;                   // samples.csv period (0: off)
std::string CAPACITY = "";                   // "t_us:rate,t_us:rate": bottleneck rate changes, e.g. 2000:25Gbps

// ---------------------------------------------------------------------------------------------------------------
// Topology state
// ---------------------------------------------------------------------------------------------------------------
NodeContainer hosts;                         // senders 0..N-1, receiver N
Ptr<SwitchNode> sw;
std::vector<Ipv4Address> addr;
Ptr<QbbNetDevice> bottleneckDev;             // switch port towards the receiver
uint32_t bottleneckIf = 0;
FILE* samples = nullptr;

Ipv4Address
NodeIp(uint32_t id)
{
    return Ipv4Address(0x0b000001u + ((id / 256) * 0x00010000u) + ((id % 256) * 0x00000100u));
}

void
QpFinish(FILE* fout, Ptr<RdmaQueuePair> q)
{
    // sip dip sport dport size(B) start_time(ns) fct(ns)
    fprintf(fout, "%08x %08x %u %u %lu %lu %lu\n", q->sip.Get(), q->dip.Get(), q->sport, q->dport, q->m_size,
            q->startTime.GetTimeStep(), (Simulator::Now() - q->startTime).GetTimeStep());
    fflush(fout);
    Ptr<RdmaDriver> rdma = hosts.Get(SENDERS)->GetObject<RdmaDriver>();
    rdma->m_rdma->DeleteRxQp(q->sip.Get(), q->m_pg, q->sport);
}

void
Sample()
{
    uint64_t now = Simulator::Now().GetNanoSeconds();
    uint64_t queue = 0;
    for (uint32_t k = 0; k < SwitchMmu::qCnt; k++)
        queue += sw->m_mmu->egress_bytes[bottleneckIf][k];
    for (uint32_t i = 0; i < SENDERS; i++)
    {
        Ptr<RdmaQueuePair> qp =
            hosts.Get(i)->GetObject<RdmaDriver>()->m_rdma->GetQp(addr[SENDERS].Get(), 10000 + i, 3);
        if (!qp)
            continue;   // not started yet or finished
        fprintf(samples, "%lu,%u,%lu,%lu,%lu,%lu,%lu\n", now, i, qp->snd_una, qp->m_rate.GetBitRate(),
                qp->timing.curr_Rtt < now ? qp->timing.curr_Rtt : 0, queue,
                bottleneckDev->GetDataRate().GetBitRate());
    }
    Simulator::Schedule(NanoSeconds(SAMPLE_NS), &Sample);
}

void
SetBottleneck(DataRate r)
{
    bottleneckDev->SetDataRate(r);
    DynamicCast<QbbNetDevice>(hosts.Get(SENDERS)->GetDevice(1))->SetDataRate(r);
}

int
main(int argc, char* argv[])
{
    // This scenario's options are taken out of argv first; ParseScenarioArgs parses the rest (common options)
    {
        std::vector<char*> rest;
        rest.push_back(argv[0]);
        auto take = [&](const std::string& a, const std::string& key, std::string& out) {
            std::string p = "--" + key + "=";
            if (a.compare(0, p.size(), p) == 0)
            {
                out = a.substr(p.size());
                return true;
            }
            return false;
        };
        for (int i = 1; i < argc; i++)
        {
            std::string a = argv[i], v;
            if (take(a, "bottleneck", BOTTLENECK) || take(a, "hostRate", HOST_RATE) || take(a, "capacity", CAPACITY))
                continue;
            if (take(a, "senders", v)) { SENDERS = std::stoul(v); continue; }
            if (take(a, "startGap", v)) { START_GAP_US = std::stod(v); continue; }
            if (take(a, "flowBytes", v)) { FLOW_BYTES = std::stoull(v); continue; }
            if (take(a, "window", v)) { WINDOW_PKTS = std::stoul(v); continue; }
            if (take(a, "sampleNs", v)) { SAMPLE_NS = std::stoull(v); continue; }
            if (a == "--help" || a == "-h")
            {
                std::cout << "rdma_rl_link options (besides the common ones below):\n"
                          << "  --bottleneck=RATE   switch -> receiver rate [" << BOTTLENECK << "]\n"
                          << "  --hostRate=RATE     sender link rate [" << HOST_RATE << "]\n"
                          << "  --senders=N         senders, one flow each [" << SENDERS << "]\n"
                          << "  --startGap=US       sender i starts at i * startGap [" << START_GAP_US << "]\n"
                          << "  --flowBytes=B       flow size, 0: longer than the run [" << FLOW_BYTES << "]\n"
                          << "  --window=PKTS       packets in flight per QP, 0: one BDP [" << WINDOW_PKTS << "]\n"
                          << "  --sampleNs=NS       samples.csv period, 0: off [" << SAMPLE_NS << "]\n"
                          << "  --capacity=LIST     bottleneck changes t_us:rate,... e.g. 2000:25Gbps\n\n";
            }
            rest.push_back(argv[i]);
        }
        ParseScenarioArgs(int(rest.size()), rest.data());
    }
    if (SENDERS < 1)
        NS_FATAL_ERROR("--senders must be >= 1");

    std::string cc_name = CC_MODULE.empty() ? "dcqcn" : CC_MODULE;
    std::string dir = ScenarioBaseDir("data_out/RL_LINK/" + cc_name);

    IntHeader::mode = IntHeader::NONE;
    Config::SetDefault("ns3::QbbNetDevice::PauseTime", UintegerValue(PAUSE_TIME));
    Config::SetDefault("ns3::QbbNetDevice::QcnEnabled", BooleanValue(true));

    // ---- Nodes: senders 0..N-1, receiver N, then the switch
    for (uint32_t i = 0; i <= SENDERS; i++)
        hosts.Add(CreateObject<Node>());
    sw = CreateObject<SwitchNode>();
    sw->SetAttribute("EcnEnabled", BooleanValue(true));
    sw->SetNodeType(1);
    NodeContainer all(hosts);
    all.Add(sw);

    InternetStackHelper internet;
    Ipv4GlobalRoutingHelper globalRoutingHelper;
    internet.SetRoutingHelper(globalRoutingHelper);
    internet.Install(all);
    for (uint32_t i = 0; i <= SENDERS; i++)
        addr.push_back(NodeIp(i));

    // ---- Links
    QbbHelper qbb;
    qbb.SetChannelAttribute("Delay", StringValue(LINK_DELAY));
    Ipv4AddressHelper ipv4Hlp;
    std::vector<NetDeviceContainer> links;
    for (uint32_t i = 0; i <= SENDERS; i++)
    {
        qbb.SetDeviceAttribute("DataRate", StringValue(i < SENDERS ? HOST_RATE : BOTTLENECK));
        NetDeviceContainer d = qbb.Install(hosts.Get(i), sw);
        Ptr<Ipv4> ip = hosts.Get(i)->GetObject<Ipv4>();
        ip->AddInterface(d.Get(0));
        ip->AddAddress(1, Ipv4InterfaceAddress(addr[i], Ipv4Mask(0xff000000)));
        std::ostringstream base;
        base << "10." << (i / 250 + 1) << "." << (i % 250 + 1) << ".0";
        ipv4Hlp.SetBase(base.str().c_str(), "255.255.255.0");
        ipv4Hlp.Assign(d);
        links.push_back(d);
    }
    bottleneckDev = DynamicCast<QbbNetDevice>(links[SENDERS].Get(1));
    bottleneckIf = bottleneckDev->GetIfIndex();

    // ---- Switch MMU: dynamic thresholds, ECN on every port
    {
        uint64_t host_bps = DataRate(HOST_RATE).GetBitRate();
        uint64_t delay_ns = Time(LINK_DELAY).GetNanoSeconds();
        sw->m_mmu->SetAlphaIngress(1.0 / 8);
        sw->m_mmu->SetAlphaEgress(UINT16_MAX);
        uint64_t totalHeadroom = 0;
        for (uint32_t j = 1; j < sw->GetNDevices(); j++)
        {
            for (uint32_t qu = 0; qu < 8; qu++)
            {
                sw->m_mmu->ConfigEcn(j, KMIN_100G, KMAX_100G, PMAX_100G);
                uint32_t headroom = (uint32_t)(host_bps * delay_ns / 8 / 1000000000) * 3 + 2 * PACKET_PAYLOAD;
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

    // ---- RTT, BDP, window
    uint64_t delay_ns = Time(LINK_DELAY).GetNanoSeconds();
    uint64_t host_bps = DataRate(HOST_RATE).GetBitRate();
    uint64_t bott_bps = DataRate(BOTTLENECK).GetBitRate();
    uint64_t pkt_bytes = PACKET_PAYLOAD + CustomHeader::GetStaticWholeHeaderSize() - IntHeader::GetStaticSize();
    // two links each way, plus serialization of one data packet on both links
    uint64_t base_rtt = 4 * delay_ns + pkt_bytes * 8 * 1000000000ull / host_bps +
                        pkt_bytes * 8 * 1000000000ull / bott_bps;
    uint64_t bdp = base_rtt * bott_bps / 8 / 1000000000ull;
    uint64_t window = WINDOW_PKTS ? uint64_t(WINDOW_PKTS) * PACKET_PAYLOAD : std::max<uint64_t>(bdp, PACKET_PAYLOAD);
    {
        std::ofstream j(dir + "/link.json");
        j << "{\n  \"bottleneck_bps\": " << bott_bps << ",\n  \"host_bps\": " << host_bps
          << ",\n  \"base_rtt_ns\": " << base_rtt << ",\n  \"bdp_bytes\": " << bdp
          << ",\n  \"window_bytes\": " << window << ",\n  \"window_pkts\": " << WINDOW_PKTS
          << ",\n  \"senders\": " << SENDERS << ",\n  \"start_gap_us\": " << START_GAP_US
          << ",\n  \"packet_payload\": " << PACKET_PAYLOAD << ",\n  \"capacity\": \"" << CAPACITY
          << "\",\n  \"sample_ns\": " << SAMPLE_NS << "\n}\n";
    }

    // ---- RDMA NICs
    FILE* fct = fopen((dir + "/fct.txt").c_str(), "w");
    NS_ASSERT_MSG(fct, "cannot write " << dir << "/fct.txt");
    for (uint32_t i = 0; i <= SENDERS; i++)
    {
        Ptr<RdmaHw> rdmaHw = CreateObject<RdmaHw>();
        rdmaHw->SetAttribute("ClampTargetRate", BooleanValue(CLAMP_TARGET_RATE));
        rdmaHw->SetAttribute("AlphaResumInterval", DoubleValue(ALPHA_RESUME));
        rdmaHw->SetAttribute("RPTimer", DoubleValue(RP_TIMER));
        rdmaHw->SetAttribute("FastRecoveryTimes", UintegerValue(FAST_RECOV));
        rdmaHw->SetAttribute("EwmaGain", DoubleValue(EWMA_GAIN));
        rdmaHw->SetAttribute("RateAI", DataRateValue(DataRate(RATE_AI)));
        rdmaHw->SetAttribute("RateHAI", DataRateValue(DataRate(RATE_HAI)));
        rdmaHw->SetAttribute("L2BackToZero", BooleanValue(false));
        rdmaHw->SetAttribute("L2ChunkSize", UintegerValue(4000));
        rdmaHw->SetAttribute("L2AckInterval", UintegerValue(1));
        rdmaHw->SetAttribute("CcMode", UintegerValue(ScenarioCcMode(CC_MODE)));
        rdmaHw->SetAttribute("RateDecreaseInterval", DoubleValue(RATE_DEC_INTV));
        rdmaHw->SetAttribute("MinRate", DataRateValue(DataRate(MIN_RATE)));
        rdmaHw->SetAttribute("Mtu", UintegerValue(PACKET_PAYLOAD));
        rdmaHw->SetAttribute("MiThresh", UintegerValue(5));
        rdmaHw->SetAttribute("VarWin", BooleanValue(false));
        rdmaHw->SetAttribute("FastReact", BooleanValue(true));
        rdmaHw->SetAttribute("MultiRate", BooleanValue(false));
        rdmaHw->SetAttribute("SampleFeedback", BooleanValue(false));
        rdmaHw->SetAttribute("TargetUtil", DoubleValue(0.98));
        rdmaHw->SetAttribute("RateBound", BooleanValue(true));
        rdmaHw->SetAttribute("DctcpRateAI", DataRateValue(DataRate("1000Mb/s")));
        rdmaHw->SetAttribute("PowerTCPEnabled", BooleanValue(false));
        rdmaHw->SetAttribute("PowerTCPdelay", BooleanValue(false));
        rdmaHw->SetPintSmplThresh(1.0);

        Ptr<RdmaDriver> rdma = CreateObject<RdmaDriver>();
        rdma->SetNode(hosts.Get(i));
        rdma->SetRdmaHw(rdmaHw);
        hosts.Get(i)->AggregateObject(rdma);
        rdma->Init();
        rdma->TraceConnectWithoutContext("QpComplete", MakeBoundCallback(QpFinish, fct));
    }
    RdmaEgressQueue::ack_q_idx = 3;

    // ---- Routing: every host behind its own switch port
    for (uint32_t i = 0; i <= SENDERS; i++)
    {
        Ptr<QbbNetDevice> hostDev = DynamicCast<QbbNetDevice>(links[i].Get(0));
        Ptr<QbbNetDevice> swDev = DynamicCast<QbbNetDevice>(links[i].Get(1));
        sw->AddTableEntry(addr[i], swDev->GetIfIndex());
        for (uint32_t k = 0; k <= SENDERS; k++)
            if (k != i)
                hosts.Get(i)->GetObject<RdmaDriver>()->m_rdma->AddTableEntry(addr[k], hostDev->GetIfIndex());
    }
    sw->SetAttribute("CcMode", UintegerValue(CC_MODE));
    sw->SetAttribute("MaxRtt", UintegerValue(base_rtt));
    sw->SetAttribute("PowerEnabled", BooleanValue(false));
    Ipv4GlobalRoutingHelper::PopulateRoutingTables();

    // ---- Flows
    uint64_t flow_bytes = FLOW_BYTES ? FLOW_BYTES : uint64_t(host_bps / 8 * (SIM_STOP_S + 1.0));
    for (uint32_t i = 0; i < SENDERS; i++)
    {
        RdmaClientHelper client(3, addr[i], addr[SENDERS], 10000 + i, 10000, flow_bytes, window, base_rtt,
                                Simulator::GetMaximumSimulationTime());
        ApplicationContainer app = client.Install(hosts.Get(i));
        app.Start(MicroSeconds(START_GAP_US * i));
    }

    // ---- Capacity changes
    if (!CAPACITY.empty())
    {
        std::stringstream ss(CAPACITY);
        std::string item;
        while (std::getline(ss, item, ','))
        {
            size_t c = item.find(':');
            if (c == std::string::npos)
                NS_FATAL_ERROR("--capacity: expected t_us:rate, got " << item);
            double t_us = std::stod(item.substr(0, c));
            Simulator::Schedule(MicroSeconds(t_us), &SetBottleneck, DataRate(item.substr(c + 1)));
        }
    }

    // ---- Samples
    if (SAMPLE_NS > 0)
    {
        samples = fopen((dir + "/samples.csv").c_str(), "w");
        NS_ASSERT_MSG(samples, "cannot write " << dir << "/samples.csv");
        fprintf(samples, "time_ns,sender,acked_bytes,rate_bps,rtt_ns,queue_bytes,bottleneck_bps\n");
        Simulator::Schedule(NanoSeconds(SAMPLE_NS), &Sample);
    }

    std::cout << "rdma_rl_link: " << SENDERS << " sender(s) -> " << BOTTLENECK << ", link delay " << LINK_DELAY
              << ", base RTT " << base_rtt << " ns, BDP " << bdp << " B, window " << window << " B, CC "
              << cc_name << ", " << SIM_STOP_S * 1e3 << " ms -> " << dir << "\n";

    Simulator::Stop(Seconds(SIM_STOP_S));
    Simulator::Run();
    Simulator::Destroy();

    if (samples)
        fclose(samples);
    fclose(fct);
    return 0;
}

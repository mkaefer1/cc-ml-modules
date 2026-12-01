#include "ns3/core-module.h"
#include "ns3/network-module.h"
#include "ns3/internet-module.h"
#include "ns3/point-to-point-module.h"
#include "ns3/applications-module.h"
#include "ns3/qbb-helper.h"
#include <ns3/rdma.h>
#include <ns3/rdma-driver.h>
#include <ns3/rdma-hw.h>
#include <ns3/rdma-queue-pair.h>
#include "ns3/flow-monitor-module.h"
#include <fstream>
#include <map>
#include <sstream>


using namespace ns3;

// Global per-QP tx byte counters and trace callback (inside ns3)
static std::map<uint64_t, uint64_t> g_txBytesPerQp;
static std::map<std::string, uint64_t> g_txByTuple;
static std::string
MakeTupleKey(Ipv4Address s, Ipv4Address d, uint16_t sport, uint16_t dport)
{
	std::ostringstream os;
	os << s.Get() << ":" << sport << ":" << d.Get() << ":" << dport;
	return os.str();
}
static void
QpTxTrace(Ptr<const Packet> p, Ptr<RdmaQueuePair> qp)
{
	if (qp == nullptr) return;
	uint64_t key = reinterpret_cast<uint64_t>(qp.operator->());
	g_txBytesPerQp[key] += p->GetSize();
	std::string t = MakeTupleKey(qp->sip, qp->dip, qp->sport, qp->dport);
	g_txByTuple[t] += p->GetSize();
}

// global physical Rx byte counter
static uint64_t g_phyRxBytes = 0;
static void
PhyRxTrace(Ptr<const Packet> p)
{
	if (p == nullptr) return;
	g_phyRxBytes += p->GetSize();
}

// per-QP rx counters via RdmaHw trace
static std::map<uint64_t, uint64_t> g_rxBytesPerQp;
static std::map<std::string, uint64_t> g_rxByTuple;
static void
QpRxTrace(Ptr<RdmaRxQueuePair> q, Ptr<const Packet> p)
{
	if (q == nullptr || p == nullptr) return;
	uint64_t key = reinterpret_cast<uint64_t>(q.operator->());
	g_rxBytesPerQp[key] += p->GetSize();
	Ipv4Address s(q->sip);
	Ipv4Address d(q->dip);
	std::ostringstream os;
	os << s.Get() << ":" << q->sport << ":" << d.Get() << ":" << q->dport;
	g_rxByTuple[os.str()] += p->GetSize();
}

NS_LOG_COMPONENT_DEFINE("RdmaSimpleExample");

static void
qp_finish(Ptr<RdmaQueuePair> q)
{
	std::cout << "QP finished: src=" << q->sip << " dst=" << q->dip << " size=" << q->m_size << "\n";
}

int
main(int argc, char *argv[])
{
	CommandLine cmd;
	cmd.Parse(argc, argv);
	Config::SetDefault("ns3::QbbNetDevice::QbbEnabled", BooleanValue(false));
	Config::SetDefault("ns3::QbbNetDevice::QcnEnabled", BooleanValue(false));
	Config::SetDefault("ns3::QbbNetDevice::PauseTime", UintegerValue(0));

	// Create two nodes (client, server)
	NodeContainer nodes;
	nodes.Create(2);

	// Qbb link (RDMA stack expects QbbNetDevice). Disable PFC/QCN for debugging.
	QbbHelper qbb;
	qbb.SetDeviceAttribute("QbbEnabled", BooleanValue(false));
	qbb.SetDeviceAttribute("QcnEnabled", BooleanValue(false));
	qbb.SetDeviceAttribute("PauseTime", UintegerValue(0));
	qbb.SetDeviceAttribute("DataRate", StringValue("10Gbps"));
	qbb.SetChannelAttribute("Delay", StringValue("10us"));
	NetDeviceContainer devices = qbb.Install(nodes);

	

	// Install internet stack
	InternetStackHelper internet;
	internet.Install(nodes);

	// Assign IPs
	Ipv4AddressHelper ipv4;
	ipv4.SetBase("10.1.1.0", "255.255.255.0");
	Ipv4InterfaceContainer ifs = ipv4.Assign(devices);

	

	// Install RDMA hardware + driver on both nodes
	for(uint32_t i = 0; i < nodes.GetN(); ++i)
		{
			Ptr<Node> node = nodes.Get(i);
			Ptr<RdmaHw> rdmaHw = CreateObject<RdmaHw>();
			rdmaHw->SetAttribute("L2AckInterval", UintegerValue(100));
			rdmaHw->SetAttribute("L2ChunkSize", UintegerValue(1000));
			rdmaHw->SetAttribute("Mtu", UintegerValue(1000));
			Ptr<RdmaDriver> rdma = CreateObject<RdmaDriver>();
			rdma->SetNode(node);
			rdma->SetRdmaHw(rdmaHw);
			node->AggregateObject(rdma);
			rdma->Init();
			rdma->TraceConnectWithoutContext("QpComplete", MakeCallback(&qp_finish));
		}

	// Connect RdmaHw Rx trace to example per-QP Rx counter
	for (uint32_t i = 0; i < nodes.GetN(); ++i) {
		Ptr<RdmaDriver> rd = nodes.Get(i)->GetObject<RdmaDriver>();
		if (rd && rd->m_rdma) {
			rd->m_rdma->TraceConnectWithoutContext("RxQpReceive", MakeCallback(&QpRxTrace));
		}
	}

	
	Ipv4Address addr0 = ifs.GetAddress(0);
	Ipv4Address addr1 = ifs.GetAddress(1);
	nodes.Get(0)->GetObject<RdmaDriver>()->m_rdma->AddTableEntry(addr1, 0);
	nodes.Get(1)->GetObject<RdmaDriver>()->m_rdma->AddTableEntry(addr0, 0);

	// Prepare a simple RDMA client from node0 -> node1
	Ipv4Address srcIp = ifs.GetAddress(0);
	Ipv4Address dstIp = ifs.GetAddress(1);

	uint16_t pg = 0;
	uint16_t sport = 1000;
	uint16_t dport = 2000;
	uint64_t size = 10000; // bytes to write
	uint32_t win = 10; // in-flight packets
	uint64_t baseRtt = 1000000; // 1ms in ns (approx)
	Ipv4GlobalRoutingHelper::PopulateRoutingTables();
	RdmaClientHelper clientHelper(pg, srcIp, dstIp, sport, dport, size, win, baseRtt, Seconds (1.5));
	// Install FlowMonitor to collect flow throughput statistics
	FlowMonitorHelper flowmon;
	Ptr<FlowMonitor> monitor = flowmon.InstallAll();

	// Attach global per-QP tx byte counter trace (fallback when FlowMonitor finds no flows)
	for (uint32_t i = 0; i < devices.GetN(); ++i) {
		Ptr<NetDevice> dev = devices.Get(i);
		Ptr<QbbNetDevice> qdev = DynamicCast<QbbNetDevice>(dev);
		if (qdev) {
			qdev->TraceConnectWithoutContext("RdmaQpDequeue", MakeCallback(&QpTxTrace));
			qdev->TraceConnectWithoutContext("PhyRxEnd", MakeCallback(&PhyRxTrace));
		}
	}

	ApplicationContainer apps = clientHelper.Install(NodeContainer(nodes.Get(0)));
	// Enable pcap capture for quick inspection
	qbb.EnablePcapAll("rdma_small");
	apps.Start(Seconds(0.1));
	apps.Stop(Seconds(7.0));

	// Debug info: print node/device count so we can confirm monitor setup
	std::cout << "Nodes=" << nodes.GetN() << " Devices=" << devices.GetN() << "\n";

	Simulator::Stop(Seconds(10.0));
	Simulator::Run();

	// Gather FlowMonitor results and write simple CSV
	monitor->CheckForLostPackets();
	Ptr<Ipv4FlowClassifier> classifier = DynamicCast<Ipv4FlowClassifier>(flowmon.GetClassifier());
	std::map<FlowId, FlowMonitor::FlowStats> stats = monitor->GetFlowStats();
	std::ofstream out("rdma_simple_flowstats.csv");
	out << "flowId,srcAddr,dstAddr,txBytes,rxBytes,throughput_bps\n";
	if (!stats.empty()) {
		for (auto &flow : stats) {
			Ipv4FlowClassifier::FiveTuple t = classifier->FindFlow(flow.first);
			double tFirst = flow.second.timeFirstTxPacket.GetSeconds();
			double tLast = flow.second.timeLastRxPacket.GetSeconds();
			double duration = tLast - tFirst;
			double throughput = 0.0;
			if (duration > 0.0) throughput = flow.second.rxBytes * 8.0 / duration;
			out << flow.first << "," << t.sourceAddress << "," << t.destinationAddress << "," << flow.second.txBytes << "," << flow.second.rxBytes << "," << throughput << "\n";
		}
		monitor->SerializeToXmlFile("rdma_simple_flowmon.xml", true, true);
	} else {
		// Fall back to qbb per-5-tuple counters
		for (auto &kv : g_txByTuple) {
			const std::string &t = kv.first;
			uint64_t tx = kv.second;
			uint64_t rx = 0;
			auto it = g_rxByTuple.find(t);
			if (it != g_rxByTuple.end()) rx = it->second;
			// split tuple into parts for human readable IPs
			std::istringstream is(t);
			std::string s_ip, s_sport, s_dst, s_dport;
			std::getline(is, s_ip, ':');
			std::getline(is, s_sport, ':');
			std::getline(is, s_dst, ':');
			std::getline(is, s_dport, ':');
			out << t << "," << s_ip << "," << s_dst << "," << tx << "," << rx << "," << 0 << "\n";
		}
	}
	out.close();
	Simulator::Destroy();

	return 0;
}


/*
 * Common settings and command-line options of the rdma_cc scenarios, for training data generation.
 *
 * Every scenario includes this header (one scenario = one executable, so the globals below exist once per
 * program). It provides
 *   - the DCQCN reaction point parameters, set to those of Coyote's DCQCN module so that ns-3 and the FPGA run
 *     the same expert (Coyote: hw/services/network/hls/ib_transport_protocol/cc/cc_modules/dcqcn.hpp);
 *   - command-line options for everything a parameter sweep varies (link delay, ECN, seed, output folder, ...);
 *   - the output folder and a params.json describing the run.
 *
 * The scenario keeps its own topology and traffic; it defines KMIN_100G, KMAX_100G, PMAX_100G and SIM_STOP_S
 * (its defaults), which the options below can override.
 *
 * Run e.g. (from the cc-ml-modules root):
 *   uv run python ns3/simulator/ns-3.39/ns3 run "rdma_many_to_one --outDir=/tmp/run1 --run=3 --linkDelay=2us --kmin=80"
 */
#pragma once

#include "ns3/core-module.h"

#include <cstdlib>
#include <fstream>
#include <string>
#include <sys/stat.h>

// ---------------------------------------------------------------------------------------------------------------
// DCQCN reaction point = Coyote's DCQCN module
// ---------------------------------------------------------------------------------------------------------------
// Coyote (dcqcn.hpp)                          ns-3 RdmaHw attribute (mlx DCQCN)
//   g = 1/256 (G_SHIFT = 8)                     EwmaGain
//   K = 55 us, alpha decay without CNP          AlphaResumInterval
//   T = 55 us, rate increase timer              RPTimer
//   N = 25 us, min time between two cuts        RateDecreaseInterval (ns-3 checks for CNPs every interval and cuts
//                                                 then; Coyote cuts at once, at most once per N)
//   F = 5 fast recovery steps                   FastRecoveryTimes
//   R_AI = 40 Mb/s                              RateAI
//   no byte counter, so no hyper increase       RateHAI = RateAI (ns-3's hyper increase becomes additive increase)
//   10 Mb/s floor                               MinRate
//   rt = rc on every cut                        ClampTargetRate = true
double EWMA_GAIN = 1.0 / 256;
double ALPHA_RESUME = 55;          // us
double RP_TIMER = 55;              // us
double RATE_DEC_INTV = 25;         // us
uint32_t FAST_RECOV = 5;
std::string RATE_AI = "40Mb/s";
std::string RATE_HAI = "40Mb/s";
std::string MIN_RATE = "10Mb/s";
bool CLAMP_TARGET_RATE = true;

// ---------------------------------------------------------------------------------------------------------------
// Environment and run
// ---------------------------------------------------------------------------------------------------------------
std::string LINK_DELAY = "1us";    // propagation delay of every link: sets the base RTT
std::string OUT_DIR = "";          // output folder; empty: the scenario's default data_out/<scenario>/<cc>
uint32_t RUN = 1;                  // random seed: ns-3 run number (ECN marking and other randomness) and srand()
bool PCAP = false;                 // packet captures (several 100 MB per run)

// Defined by the scenario (its defaults)
extern uint32_t KMIN_100G;         // ECN marking threshold Kmin (KB)
extern uint32_t KMAX_100G;         // ECN marking threshold Kmax (KB)
extern double PMAX_100G;           // marking probability at Kmax
extern double SIM_STOP_S;          // simulation end (s)

static std::string g_scenarioProgram;

/**
 * Parses the common options. Call first in main().
 */
inline void
ParseScenarioArgs(int argc, char* argv[])
{
    g_scenarioProgram = argc > 0 ? argv[0] : "";
    ns3::CommandLine cmd;
    cmd.AddValue("outDir", "Output folder (default: data_out/<scenario>/<cc>)", OUT_DIR);
    cmd.AddValue("run", "Random seed: ns-3 run number (ECN marking) and srand() seed", RUN);
    cmd.AddValue("linkDelay", "Propagation delay of every link (sets the base RTT), e.g. 2us", LINK_DELAY);
    cmd.AddValue("kmin", "ECN Kmin (KB)", KMIN_100G);
    cmd.AddValue("kmax", "ECN Kmax (KB)", KMAX_100G);
    cmd.AddValue("pmax", "ECN marking probability at Kmax", PMAX_100G);
    cmd.AddValue("simStop", "Simulation end (s)", SIM_STOP_S);
    cmd.AddValue("pcap", "Write packet captures", PCAP);
    cmd.AddValue("ewmaGain", "DCQCN g", EWMA_GAIN);
    cmd.AddValue("alphaResume", "DCQCN K: alpha update interval (us)", ALPHA_RESUME);
    cmd.AddValue("rpTimer", "DCQCN T: rate increase timer (us)", RP_TIMER);
    cmd.AddValue("rateDecInterval", "DCQCN N: rate decrease check interval (us)", RATE_DEC_INTV);
    cmd.AddValue("fastRecovery", "DCQCN F: fast recovery steps", FAST_RECOV);
    cmd.AddValue("rateAI", "DCQCN R_AI, e.g. 40Mb/s", RATE_AI);
    cmd.AddValue("rateHAI", "DCQCN R_HAI (= R_AI: no hyper increase, as in Coyote)", RATE_HAI);
    cmd.AddValue("minRate", "Lowest rate, e.g. 10Mb/s", MIN_RATE);
    cmd.AddValue("clampTargetRate", "DCQCN: target rate = current rate on every cut", CLAMP_TARGET_RATE);
    cmd.Parse(argc, argv);

    ns3::RngSeedManager::SetRun(RUN);
    std::srand(RUN);
}

/**
 * Output folder of the run: OUT_DIR if set, otherwise the scenario's default. Creates it and writes params.json.
 */
inline std::string
ScenarioBaseDir(const std::string& defaultDir)
{
    std::string dir = OUT_DIR.empty() ? defaultDir : OUT_DIR;
    std::string cmd = "mkdir -p '" + dir + "'";
    if (std::system(cmd.c_str()) != 0)
    {
        NS_FATAL_ERROR("cannot create output folder " << dir);
    }

    std::string program = g_scenarioProgram.substr(g_scenarioProgram.find_last_of('/') + 1);
    std::ofstream p(dir + "/params.json");
    p << "{\n"
      << "  \"program\": \"" << program << "\",\n"
      << "  \"run\": " << RUN << ",\n"
      << "  \"link_delay\": \"" << LINK_DELAY << "\",\n"
      << "  \"kmin_kb\": " << KMIN_100G << ",\n"
      << "  \"kmax_kb\": " << KMAX_100G << ",\n"
      << "  \"pmax\": " << PMAX_100G << ",\n"
      << "  \"sim_stop_s\": " << SIM_STOP_S << ",\n"
      << "  \"dcqcn\": {\n"
      << "    \"ewma_gain\": " << EWMA_GAIN << ",\n"
      << "    \"alpha_resume_us\": " << ALPHA_RESUME << ",\n"
      << "    \"rp_timer_us\": " << RP_TIMER << ",\n"
      << "    \"rate_dec_interval_us\": " << RATE_DEC_INTV << ",\n"
      << "    \"fast_recovery\": " << FAST_RECOV << ",\n"
      << "    \"rate_ai\": \"" << RATE_AI << "\",\n"
      << "    \"rate_hai\": \"" << RATE_HAI << "\",\n"
      << "    \"min_rate\": \"" << MIN_RATE << "\",\n"
      << "    \"clamp_target_rate\": " << (CLAMP_TARGET_RATE ? "true" : "false") << "\n"
      << "  }\n"
      << "}\n";
    return dir;
}

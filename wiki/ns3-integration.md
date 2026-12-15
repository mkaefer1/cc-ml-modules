# Running a module in ns-3

ns-3 does not run HLS. But HLS code is ordinary C++: compiled with g++, the hardware-specific parts are
ignored or emulated in software (as in Vitis' own C simulation). ns-3 therefore runs the module's
**computation**, bit-exactly, but not its **hardware behavior** (timing, FIFOs, parallelism).

## What happens to HLS code under g++

| HLS element | In Vitis HLS (hardware) | Under g++ (ns-3, `ccml check-hls`) |
|---|---|---|
| `#pragma HLS ...` | controls the circuit (pipelining, interfaces, BRAM) | ignored |
| `ap_uint<N>`, `ap_fixed<W,I>` | wires and registers of exactly that width | C++ classes emulating the same widths, rounding and saturation: bit-exact |
| `hls::stream<T>` | an AXI-Stream port or FIFO | a software queue |
| `static` arrays | BRAM | ordinary memory |
| function call | a circuit that runs every cycle | an ordinary call, as often as it is called |

## Which parts ns-3 uses

```
ns-3 RdmaHw, CC mode 12 (QP setup, ACK/NACK, CNP, QP done)        src/point-to-point/model/rdma-hw.cc
   │
   ▼
CcMl runtime: per QP a module Qp, decision log, training policy     src/point-to-point/model/cc-ml.{h,cc}
   │  cc_ml_sim::Qp::step(Event)                                     include/cc_ml/sim/api.hpp (plain C++)
   ▼
glue: Event → ccEvent (ns → cycles), policy → model                 include/cc_ml/sim/glue.hpp,
   │                                                                 out/sim/<module>/sim_<module>.cpp (generated)
   ▼
ml_general::step(state, ev, rate, model)       modules/ml_general/module.hpp
   ├─ cc_ml::general_v1::update() / infer()     include/cc_ml/features/general_v1.hpp: per-QP feature state
   ├─ model(x): the network (model.hpp → firmware/, hls4ml) or a training policy (float MLP, ns-3 side)
   └─ cc_ml::apply_log2_factor()                include/cc_ml/rate_integrator.hpp
   ▼
rate_mbps → RdmaHw::CcMlChangeRate(qp) (at most the NIC rate) ──►  ns-3 paces the QP's packets
```

- **Used, the same code as in hardware:** the per-QP state, the feature set, the hls4ml model, the rate
  integrator, and Coyote's interface definitions (`cc_types.hpp`).
- **Not used:** the generated HLS top (`cc_ext_ml_general_top`: streams, static state table, interface pragmas) and
  everything in Coyote around the module (RoCE stack, fanout FIFOs, `cc_ext_modules`, `cc_rate_mux`,
  `tx_rate_table` pacing). ns-3 has its own RDMA model and pacing.

**Never call the HLS top from ns-3.** It keeps the state in a `static` table, and all simulated NICs run in
one process, so every host would share it. ns-3 keeps one `<module>::QpState` per QP and calls `<module>::step()`.
Every module has this interface, so one adapter serves all modules.

`<module>::step()` takes the model as a template parameter: the HLS top and the testbench use the module's network
(`NetworkModel`), the ns-3 glue can pass a training policy instead. Everything else (features, inference points,
action clamp, rate integrator) is the module's own code in both cases.

### What ns-3 does not reproduce

- **Latency:** in hardware a rate update arrives some tens of cycles later (FIFOs, pipeline, model); in ns-3
  instantly. Negligible against µs RTTs; the adapter can delay it with `Simulator::Schedule` if needed.
- **Throughput and drops:** hardware drops events when the module is slower than one event per 9 cycles or
  its FIFO is full; ns-3 processes every event. The hardware drop counters show whether this happens.
- **Pacing precision:** hardware turns the rate into an integer packet gap in cycles; ns-3 uses the rate.
- **Resources and timing:** only Vitis HLS synthesis shows whether the module fits and meets 250 MHz.

ns-3 tests *what* the module decides; synthesis and hardware runs test *whether* it decides fast enough and fits.

## Build: `ccml sim`

```
uv run ccml sim                 # all modules; or: ccml sim ml_general rl_general
```

writes `out/sim/` and is picked up by ns-3 automatically:

| File | Content |
|---|---|
| `<module>/rocev2_config.hpp` | generated from Coyote's template with the default build values (`--set KEY=VALUE` to override, `--no-ack-ecn`) |
| `<module>/ap_axi_sdata.h` | stub, Coyote's `axi_utils.hpp` includes it and hls4ml does not ship it |
| `<module>/module_config.hpp` | generated from `module.toml` (module ID, action range), included by `module.hpp` |
| `<module>/sim_<module>.cpp` | the module behind the simulator interface (`glue.hpp`): traits, `ModuleInfo`, `ccml_sim_module_<module>()` |
| `<module>/flags.txt` | the glue's g++ flags, for a manual check |
| `sim_registry.cpp` | `cc_ml_sim::all_modules()`: the compiled modules |
| `cc_ml.cmake` | `CC_ML_SOURCES` (registry, glue and firmware per module) with **per-source** options, `CC_ML_INCLUDE_DIRS` |

ns-3's `src/point-to-point/CMakeLists.txt` includes `<cc-ml-modules>/out/sim/cc_ml.cmake` if it exists (or
`-DCC_ML_SIM_CMAKE=<file>` at configure), adds the sources to the point-to-point library and defines
`CC_ML_ENABLED` for `cc-ml.cc`. Without the file, ns-3 builds as before and mode 12 fails with a message.

Why per-source options: every module has a `module.hpp` and a `module_config.hpp`, so each module's glue is
compiled with its own include path. And each module's glue and firmware get `-Dnnet=nnet_<module>`: two hls4ml
networks otherwise share `nnet::` template instantiations, and since `WEIGHTS_DIR` is baked into
`nnet_helpers.h`'s templates, one network would load the other's weights (one definition rule).

Notes:

- **Warnings:** ns-3 builds with warnings as errors. Generated, vendor and Coyote headers (and the hls4ml
  firmware, which has unused labels and sign comparisons) are therefore system includes, and the firmware
  `.cpp` files get `-w`. The module's own headers and `include/cc_ml/` are normal includes: their warnings count.
  `#pragma HLS` lines are unknown to g++, hence `-Wno-unknown-pragmas`. The glue is tested with
  `-Wall -Wextra -Werror`.
- **Weights:** outside synthesis, hls4ml's network loads its weights at runtime from `WEIGHTS_DIR`, set to the
  module's `firmware/weights` (absolute). New weights of an existing network need no rebuild; a module's first
  network (new `firmware/`) needs `ccml sim` and a rebuild.
- **Absolute paths:** into this repository, its `.venv` (hls4ml's `ap_types`) and the Coyote checkout. Rerun
  `ccml sim` after moving them, recreating the venv, or adding a module.
- **Rebuild:** `ccml sweep`, `ccml rl` and `ccml rl-eval` build the scenarios they run (`./ns3 build`); CMake
  notices a changed `cc_ml.cmake`. A first `cc_ml.cmake` or a new scenario needs `./ns3 configure` (the RL commands
  run it when the build fails). The full rebuild takes long on a small machine: `./ns3 build -j 4 <scenario>`.
- **Same versions:** ns-3, `ccml check-hls` and the Coyote build should use the same checkouts of both
  repositories, and the same build values (`--set`), or simulation and hardware run different code.

## CC mode 12 in `RdmaHw` (ns-3 side)

The hosts' `RdmaHw` runs CC mode 12 when a scenario gets `--ccModule=<name or ID>` (the switches keep the
scenario's mode, i.e. ECN marking). The hooks (`rdma-hw.cc`, marked `m_cc_mode == 12`):

| ns-3 | `cc_ml_sim::Event` → `ccEvent` | Note |
|---|---|---|
| `AddQueuePair` | `EV_INIT` | the module's start rate (line rate), or `--initRate` (training) |
| `ReceiveAck` (ACK) | `EV_ACK`: `psn = seq / mtu`, `n_acked` from the `snd_una` advance, `ece` = CNP flag of the ACK, `rtt` | `rtt_valid` only if the sequence number is in `seq_time_map` (ns-3's other RTTs are garbage) |
| `ReceiveAck` (NACK) | `EV_NAK` | |
| `ReceiveCnp` | `EV_CNP` | separate CNP packets, if a scenario sends them |
| `QpComplete` | — | logs the flow's last interval, drops the state |
| — | `EV_TIMEOUT` | the ns-3 RDMA model has no retransmission timeout |

Times become FPGA cycles (`ns / CLOCK_PERIOD_NS`, 32-bit wrap) in `glue.hpp`, exactly as the dataset replay
(`replay_main.hpp`) does, so features compute the same in replay, ns-3 and hardware. The QP's key is
`(node id << 32) | qp id`; the module sees the low 16 bits as `qpn` (only for its own bookkeeping).

### Scenario options (all `rdma_cc` scenarios, `rdma-scenario-common.h`)

| Option | Meaning |
|---|---|
| `--ccModule=ml_general` | the module (name or Coyote ID) decides the rate instead of DCQCN |
| `--policy=FILE` | a policy written by `ccml rl` (float MLP, file version 1) or `ccml rl-qat` (the quantized actor with its fixed-point formats, version 2) decides instead of the module's network (`network`: default). Format: `cc_ml/rl/policy.py` |
| `--logs=false` | skip the queue, per-packet and DCQCN-state CSVs of the `rdma_cc` scenarios (~300 MB per run; FCT and params are still written). `ccml rl` trains with it, `ccml rl-eval` keeps the logs |
| `--policySample=true` | sample y ~ Normal(mean, exp(log_std)) (exploration during training) |
| `--policySeed=N` | seed of the sampling (default `--run`) |
| `--ccLog=true` | log every decision to `<outDir>/decisions.bin` (+ `.json`), see below |
| `--initRate=MBPS` | start rate of every QP instead of line rate |

The same values go into `params.json`.

### Decision log (`decisions.bin`)

One binary record per decision of a QP, plus a last record when the flow finishes (kind 2) or the simulation ends
(kind 3). `decisions.bin.json` describes it (module, feature names, record size). A record: key, flow,
time, the length of the interval it closes, kind, the rate before the decision, the policy's mean and the action
as sampled (before the module's clamp), the statistics of the closed interval (acked bytes, ACKs, ECN echoes,
NAKs, CNPs, RTT samples: count, sum, min, max), then the feature vector as float. The reward of a decision is
therefore in the QP's **next** record. Reader: `cc_ml/rl/transitions.py`.

## The RL scenario `rdma_rl_link`

N senders (default 1) behind one switch, one receiver behind a bottleneck link (`--bottleneck`). Every sender
writes one long flow; the window is 64 packets per QP as in Coyote (`--window`). PFC on. Writes `link.json`
(bottleneck, base RTT, BDP, window) and `samples.csv` (per sender every `--sampleNs`: acked bytes, rate, RTT,
bottleneck queue, bottleneck rate), from which `ccml rl-eval` computes its metrics for any CC. `--capacity`
changes the bottleneck rate during the run. See [rl-training.md](rl-training.md).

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
ns-3 RdmaHw (ACK, NACK, QP setup)
   │  adapter: build ccEvent (units → cycles, CNP flag → ece)
   ▼
ml_general::step(state, ev, rate)            modules/ml_general/module.hpp
   ├─ cc_ml::general_v1::update() / infer()   include/cc_ml/features/general_v1.hpp: per-QP feature state
   ├─ ml_general::model()                     model.hpp: features → ml_general_net() → action
   │                                          + firmware/ (hls4ml: ml_general_net.cpp, weights)
   └─ cc_ml::apply_log2_factor()              include/cc_ml/rate_integrator.hpp
   ▼
adapter: rate_mbps → ChangeRate(qp)  ──►  ns-3 paces the QP's packets
```

- **Used, the same code as in hardware:** the per-QP state, the feature set, the hls4ml model, the rate
  integrator, and Coyote's interface definitions (`cc_types.hpp`).
- **Not used:** the generated HLS top (`cc_ext_ml_general_top`: streams, static state table, interface pragmas) and
  everything in Coyote around the module (RoCE stack, fanout FIFOs, `cc_ext_modules`, `cc_rate_mux`,
  `tx_rate_table` pacing). ns-3 has its own RDMA model and pacing.

**Never call the HLS top from ns-3.** It keeps the state in a `static` table, and all simulated NICs run in
one process, so every host would share it. ns-3 keeps one `<module>::QpState` per QP and calls `<module>::step()`.
Every module has this interface, so one adapter serves all modules.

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
uv run ccml sim ml_general
```

writes `out/ml_general/sim/`:

| File | Content |
|---|---|
| `include/rocev2_config.hpp` | generated from Coyote's template with the default build values (`--set KEY=VALUE` to override, `--no-ack-ecn`) |
| `include/ap_axi_sdata.h` | stub, Coyote's `axi_utils.hpp` includes it and hls4ml does not ship it |
| `include/module_config.hpp` | generated from `module.toml` (module ID, action range), included by `module.hpp` |
| `cc_ml.cmake` | `CC_ML_INCLUDE_DIRS` (module, `include/`), `CC_ML_SYSTEM_INCLUDE_DIRS`, `CC_ML_SOURCES` (hls4ml firmware), `CC_ML_DEFINITIONS` (`WEIGHTS_DIR`), `CC_ML_COMPILE_OPTIONS` (`-Wno-unknown-pragmas`) |
| `flags.txt` | the same as g++ flags |

In ns-3's `src/point-to-point/CMakeLists.txt`, after `build_lib()`, configured with `-DCC_ML_SIM_CMAKE=<out>/cc_ml.cmake`:

```cmake
include(${CC_ML_SIM_CMAKE})
target_include_directories(${libpoint-to-point} PRIVATE ${CC_ML_INCLUDE_DIRS})
target_include_directories(${libpoint-to-point} SYSTEM PRIVATE ${CC_ML_SYSTEM_INCLUDE_DIRS})
target_compile_definitions(${libpoint-to-point} PRIVATE ${CC_ML_DEFINITIONS})
target_sources(${libpoint-to-point} PRIVATE ${CC_ML_SOURCES})
target_compile_options(${libpoint-to-point} PRIVATE ${CC_ML_COMPILE_OPTIONS})
```

Notes:

- **Warnings:** ns-3 builds with warnings as errors. Generated, vendor and Coyote headers (and the hls4ml
  firmware, which has unused labels and sign comparisons) are therefore system includes, and the firmware
  `.cpp` files get `-w`. The module's own headers and `include/cc_ml/` are normal includes: their warnings count.
  `#pragma HLS` lines are unknown to g++, hence `-Wno-unknown-pragmas`. Tested with `-Wall -Wextra -Werror`.
- **Weights:** outside synthesis, hls4ml's network (`ml_general_net()`) loads its weights at runtime from
  `WEIGHTS_DIR/<name>.txt` (default `"weights"`, relative to the working directory). `CC_ML_DEFINITIONS`
  sets the absolute path.
- **Absolute paths:** into this repository, its `.venv` (hls4ml's `ap_types`) and the Coyote checkout. Rerun
  `ccml sim` after moving them, recreating the venv, or adding or regenerating `firmware/`.
- **Same versions:** ns-3, `ccml check-hls` and the Coyote build should use the same checkouts of both
  repositories, and the same build values (`--set`), or simulation and hardware run different code.

## Adapter in `RdmaHw` (ns-3 side)

A new `cc_mode`, e.g. 12 "Coyote external module", next to mode 11 (libtorch):

```cpp
#include "module.hpp"          // modules/ml_general/module.hpp (include dirs from ccml sim)

// in RdmaQueuePair (one per QP, i.e. per NIC and flow):
ml_general::QpState cc_state;

// QP setup:
ccEvent init(CC_EV_INIT, qpn16);
ApplyCc(qp, init);

// ReceiveAck (ACK and NACK):
ccEvent ev(isNack ? CC_EV_NAK : CC_EV_ACK, qpn16);
ev.ts        = uint32_t(now_ns / CLOCK_PERIOD_NS);           // cycles, wraps like in hardware
ev.psn       = seq / payload_size;
ev.n_acked   = 1;
ev.ece       = cnp;                                           // CNP flag in the ACK = ECN echo
ev.rtt_valid = seq_was_in_seq_time_map;
ev.rtt       = uint32_t(curr_rtt_ns / CLOCK_PERIOD_NS);
ApplyCc(qp, ev);

void RdmaHw::ApplyCc(Ptr<RdmaQueuePair> qp, const ccEvent& ev) {
    ap_uint<32> rate_mbps;
    if (ml_general::step(qp->cc_state, ev, rate_mbps))
        ChangeRate(qp, DataRate(uint64_t(rate_mbps) * 1000000));
}
```

| `ccEvent` | from ns-3 | Note |
|---|---|---|
| `qpn` | own per-NIC counter | must be < `MAX_QPS`; identifies the QP only, the state lives in the QP |
| `ts`, `rtt` | ns ÷ `CLOCK_PERIOD_NS` (4) | same unit as hardware, so features compute the same |
| `ece` | CNP flag in the ACK header | matches `EN_ACK_ECN` in Coyote |
| `rtt_valid` | sequence number found in `seq_time_map` | also filters ns-3's garbage RTTs |
| `CC_EV_TIMEOUT` | — | the ns-3 RDMA model has no retransmission timeout |
| `CC_EV_CNP` | separate CNP packets, if the scenario sends them | optional |

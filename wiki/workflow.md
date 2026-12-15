# Workflow: from simulation data to a model on the FPGA

End-to-end flow for an ML congestion-control module (example: `ml_general`, Coyote name `EXT_ML_GENERAL`,
ID 17), from generating training data in ns-3 to running the module in Coyote on real hardware.

```
 1 ns-3 (DCQCN as expert) ──► packet logs (CSV)
 2 replay through the feature set ──► dataset (features, label)
 3 train (PyTorch + Brevitas) ──► out/<module>/train/model.pt
 4 convert (hls4ml) ──► modules/<module>/firmware/  bit-exact check vs. PyTorch
 5 module code (feature set + model + integrator) ──► ccml check-hls
 6 ns-3 closed loop (same C++ module) ──► FCT, queues, throughput   ──┐ DAgger: new states
                                                                      └──► back to 2
 7 Vitis HLS synthesis ──► II, resources
 8 deploy into Coyote ──► shell build ──► bitstream
 9 hardware run (cc_benchmark, -c 17) ──► counters, throughput, latency
```

The rule behind all steps: **the module's C++ code is the single source of truth.** The same feature set
and model run when building the dataset, in ns-3 and on the FPGA. See [model-design.md](model-design.md)
for the design and [ns3-integration.md](ns3-integration.md) for the simulator side.

## Status

| Step | Status |
|---|---|
| 1 Data generation | Works: `ccml sweep` over the `rdma_cc` scenarios, DCQCN with Coyote's parameters, Parquet output |
| 2 Dataset | Works: `ccml dataset` (replay through the feature set, interval labels), shared per feature set |
| 3 Training | Pipeline done (`ccml train`: dataset, splits, sampling, metrics, plots); `ml_general`: Jolanda's network and asymmetric loss |
| 4 Conversion | Works (`ccml convert` + `ccml check-model`, bit-exact); `model.hpp` calls the network once `firmware/` exists |
| 5 Module code | Done: shared feature set `general_v1`, rate integrator, generated HLS top; per module `module.hpp`, `model.hpp` |
| 6 ns-3 closed loop | Works: `ccml sim` compiles all modules into ns-3, CC mode 12 (`--ccModule`); `ml_general` vs DCQCN checked on `rdma_rl_link` |
| 6b Reinforcement learning | `ccml rl` / `rl-eval` / `rl-export` work (PPO in ns-3); long runs and reward tuning to do ([rl-training.md](rl-training.md)) |
| 7 Synthesis | Possible through Coyote's build (below); not run yet |
| 8 Deploy + build | `ccml deploy` works (and checks the registration); ID 17 registered in Coyote |
| 9 Hardware run | `cc_benchmark -c 17` works; no rate trace export yet |

## 1. Generate training data in ns-3

Details: [data-generation.md](data-generation.md).

ns-3 with the RDMA model and Jolanda's `rdma_cc` scenarios lives in `ns3/simulator/ns-3.39` (her ML mode and
libtorch removed, scenarios configurable from the command line, DCQCN set to Coyote's parameters). Configure
once with `ns3/simulator/ns-3.39/configure.sh`, then:

```
uv run ccml sweep sweeps/dcqcn_base.toml
```

runs every combination of scenario, link delay (base RTT), ECN setting and seed in the sweep file in parallel
and writes `out/ns3/<sweep>/<run>/packets.parquet` (the training data: `DATA_TX` rows with DCQCN's rate,
`ACK` rows with RTT and ECN echo), DCQCN state and queue logs, `params.json`, and a `manifest.csv`.

Pitfalls: RTTs of ACKs whose sequence number was not stored are garbage (absolute simulation time), filter
them.

## 2. Build the dataset

```
uv run ccml dataset ml_general out/ns3/dcqcn_base
```

Replays each flow's events in order through the module's feature set (`include/cc_ml/features/general_v1.hpp`,
the same C++ as in hardware, compiled into `include/cc_ml/replay_main.hpp`) and writes one row per inference point
(every 16.4 µs per flow): the 8 features and `label_raw = log2(expert rate at the next point / expert rate now)`,
which training clips to the module's action range. Modules with the same feature set share the dataset.
Output: `out/datasets/general_v1/<sweep>/<run id>.parquet`, `manifest.csv`, `dataset.json`. Details and the
reasoning behind label, inference points and action: [data-generation.md](data-generation.md).

Split train/test **by scenario or run (seed)**, never by random rows.

## 3. Train

```
uv run ccml train ml_general
```

Trains `build_model()` from `modules/ml_general/network.py` with the loss from `modules/ml_general/loss.py` on the dataset (settings in
`modules/ml_general/train.toml`): splits by run (train, val = held-out seeds, held-out scenarios, held-out link delays),
at most 200,000 rows per scenario, metrics per split that separate the expert's cuts, keeps and increases.
After training, `to_export()` folds the network's input BatchNorm into its first layer and the folded network
is fine-tuned briefly. Output: `out/<module>/train/` (`model.pt` of the folded network, `metrics.json`, plots,
`convert_inputs.npy`). Network and loss are Jolanda's (architecture, asymmetric loss). The network
contract (input `ap_fixed<16,1>`, output y as `ap_fixed<12,2>`) is in [training.md](training.md).

## 4. Convert to HLS

```
uv run ccml convert ml_general
uv run ccml check-model ml_general
```

Brevitas → QONNX → hls4ml (Vitis backend, `io_parallel`, U55C, 4 ns). Generates the C++ network
`<module>_net()`, checks it bit-exactly against PyTorch on validation feature vectors and its output type,
and installs it into `modules/<module>/firmware/` (`--no-install` keeps it in `out/<module>/hls_prj/`).
`model.hpp` calls it from then on; `ccml check-model` checks that chain against PyTorch too. See
[training.md](training.md) and [convert-output.md](convert-output.md).

## 5. Module code

In `modules/<module>/`: `module.hpp` holds the per-QP state (`<module>::QpState`) and the step function
(`<module>::step()`) that chains the feature set, the model and the rate integrator; `model.hpp` runs the network
and returns the action (log2 factor). Shared, in `include/cc_ml/`: the feature set (`features/general_v1.hpp`:
feature state, update per event, inference points, the feature vector), the rate integrator and the fixed-point
helpers. Generated from `module.toml` (`cc_ml/coyote/templates/`): the HLS top `cc_ext_<module>.cpp` (streams,
state table) and `module_config.hpp` (module ID, action range). Rules: only use Coyote's interface
(`cc_types.hpp`, `rocev2_config.hpp`), its constants instead of literal values, no `static` state inside the logic.

```
uv run ccml check-hls ml_general
```

compiles the module with g++ (no Vitis) and runs the testbench of the shared headers
(`include/cc_ml/tests/tb_cc_ml.cpp`) and `modules/ml_general/tests/tb_ml_general.cpp`.

## 6. Test in ns-3 (closed loop)

```
uv run ccml sim                                  # compile all modules into ns-3 (out/sim/cc_ml.cmake)
cd ns3/simulator/ns-3.39 && uv run --project ../../.. python ./ns3 build -j 4 rdma_many_to_one rdma_rl_link
build/examples/rdma_cc/ns3.39-rdma_many_to_one-optimized --outDir=/tmp/m2o_ml --ccModule=ml_general
```

Every `rdma_cc` scenario takes `--ccModule=<name or ID>`: the hosts then run CC mode 12, which passes ACKs, NACKs
and CNPs through the module's own C++ (features, network, rate integrator) and applies its rates. Without
`--ccModule` the scenarios run DCQCN as before. Details: [ns3-integration.md](ns3-integration.md).

Run the same scenarios with the module and with DCQCN and compare throughput, switch queue lengths, fairness and
flow completion times (`fct-*.txt`, `queue-*.csv`). This, not the test MAE, decides whether a model works. For
single-bottleneck comparisons `ccml rl-eval <module> --cc dcqcn,network,module:<other>` runs the cases of the
module's `rl.toml` and reports utilization, queueing delay and fairness for every controller.

**DAgger:** log the states the model reaches in closed loop (`--ccLog=true` writes them to `decisions.bin`), let
DCQCN compute its decision in parallel as a shadow, add these rows to the dataset (step 2), retrain (step 3).
2–4 rounds. (The shadow DCQCN is not implemented.)

**Reinforcement learning** replaces steps 1–3 for modules like `rl_general`: `ccml rl` trains a policy in ns-3
closed loop, `ccml rl-export` turns it into the module's quantized actor, then steps 4 onwards as usual. See
[rl-training.md](rl-training.md).

## 7. Synthesize (II and resources)

Synthesis runs inside Coyote's build, on a machine with Vitis HLS and Vivado (after step 8's deploy):

```
cd ~/git/eth/Coyote/examples/cc_benchmark/hw && mkdir -p build_hw && cd build_hw
cmake ../ -DFDEV_NAME=u55c -DCC_EXT_MODULES=EXT_ML_GENERAL
make services.cc_ext_ml_general
```

Report: `network/hls/cc_ext/ml_general/cc_ext_ml_general_prj/solution1/syn/report/` in the build directory.
Check: **II ≤ 9** (the module must accept an event every 9 cycles), timing at 250 MHz, LUT/FF/DSP/BRAM.
Use the same Vitis HLS version as Coyote's Vivado.

## 8. Deploy into Coyote and build the bitstream

1. Commit the module in cc-ml-modules (so the deploy marker records a clean revision).
2. Deploy:

   ```
   uv run ccml deploy ml_general
   ```

   writes `hw/services/network/hls/cc_ext/ml_general`: the module's C++, the shared headers (`cc_ml/`) and the
   files generated from `module.toml` (HLS top, `module_config.hpp`, build files), with the marker `DEPLOYED.md`;
   never edit the copy. It also lists what is missing if the module is not registered in Coyote (below).
3. Commit the copy in the network-stack submodule, then bump the submodule in Coyote.
4. Build the shell with the module (the module sits in the shell, so every new model needs a shell build):

   ```
   cd ~/git/eth/Coyote/examples/cc_benchmark/hw/build_hw
   cmake ../ -DFDEV_NAME=u55c -DCC_EXT_MODULES=EXT_ML_GENERAL
   make project && make bitgen                    # -> bitstreams/cyt_top.bit
   ```

   `-DCC_DEFAULT_MODULE=EXT_ML_GENERAL` makes it active after reset; otherwise DCQCN is, and software selects
   17 at runtime.
5. Driver (only when it changed): `cd ~/git/eth/Coyote/driver && make TARGET_PLATFORM=ultrascale_plus`.
6. Software: in `examples/cc_benchmark/sw`, build once with `-DINSTANCE=server` and once with
   `-DINSTANCE=client`.

## 9. Test on hardware

1. Program both nodes (HACC): `util/program_hacc_local.sh <cyt_top.bit> <coyote_driver.ko>`.
2. Run, server first, both selecting the module with `-c 17`:

   ```
   ./server -c 17
   ./client -i <server mgmt IP> -o 1 -c 17 -r 10      # WRITE; -x/-X min/max transfer size
   ```

   `-c 0` (DCQCN) and `-c 16` (EXT_IDENTITY) give the baselines with the same bitstream.
3. **Congestion:** a two-node ping-pong never builds a queue. Use DENIM to mark ECN CE in the RX path
   (`EN_DENIM` in `cc_benchmark/hw`, controlled with `examples/13_denim`'s tool), or real incast with several
   senders. The receiver must be built with `EN_ACK_ECN=1` (default) so CE marks reach the sender's ACKs.
4. **Check:**
   - `cat /sys/kernel/coyote_sysfs_0/cyt_attr_cc_module` shows `17 (EXT_ML_GENERAL)`;
   - `cat /sys/kernel/coyote_sysfs_0/cyt_attr_nstats`: CC ACK events and ACK events with ECN echo
     (signals reach the module), **CC events dropped (module FIFO) = 0** (the module keeps up), retransmissions
     and timeouts;
   - throughput and latency from `cc_benchmark`, compared with the baselines.

Missing for a direct comparison with ns-3: a trace of events and rate decisions from the FPGA to the host
(phase 6 of Coyote's CC plan). With it, recorded hardware events can be replayed through the module in
software and the decisions compared bit for bit, and the hardware's RTT/ECN/ACK distributions can be checked
against the simulation.

## Register a new module

A new module needs a folder in this repository and four entries in Coyote (the same as commit `e256f13b`
"CC: register external module EXT_ML_GENERAL (ID 17)" there):

1. **Here:** copy a module folder to `modules/<name>/`, set `coyote` (`EXT_<NAME>`), `id` (next free ID ≥ 16),
   `description`, `features` and the action range in `module.toml`, rename the namespace in `module.hpp`,
   `model.hpp` and the testbench, and replace `network.py` / `loss.py` / `train.toml` as needed. Delete a copied
   `firmware/` (it belongs to the other module's network).
2. **Coyote, network-stack submodule** (`hw/services/network`):
   - `hls/ib_transport_protocol/cc/cc_types.hpp`: `static const uint8_t CC_MOD_ID_EXT_<NAME> = <id>;`
   - `hls/rocev2/CMakeLists.txt`: `EXT_<NAME>` in `CC_EXT_MODULES_SUPPORTED`
3. **Coyote:**
   - `sw/include/coyote/cDefs.hpp`: `EXT_<NAME> = <id>,` in `enum CcModule`
   - `driver/src/coyote_sysfs.c`: `case 0x<id in hex>: return "EXT_<NAME>";` in the module name lookup
   - `examples/cc_benchmark/sw/src/{client,server}/main.cpp`: the ID in the `--cc_module` help
4. `uv run ccml check-hls <name>` (needs step 2: the generated code uses `CC_MOD_ID_EXT_<NAME>`), then
   `uv run ccml deploy <name>`, which also reports any entry of steps 2–3 that is still missing. Commit the
   deployed copy and the registration in the submodule, then the submodule bump and the rest in Coyote.

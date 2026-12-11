# Workflow: from simulation data to a model on the FPGA

End-to-end flow for an ML congestion-control module (example: `ml_general`, Coyote name `EXT_ML_GENERAL`,
ID 17), from generating training data in ns-3 to running the module in Coyote on real hardware.

```
 1 ns-3 (DCQCN as expert) ──► packet logs (CSV)
 2 replay through the feature stage ──► dataset (features, label)
 3 train (PyTorch + Brevitas) ──► out/<module>/train/model.pt
 4 convert (hls4ml) ──► model/firmware/                 bit-exact check vs. PyTorch
 5 module code (features/ + model/ + integrator) ──► tools/check_hls.py
 6 ns-3 closed loop (same C++ module) ──► FCT, queues, throughput   ──┐ DAgger: new states
                                                                      └──► back to 2
 7 Vitis HLS synthesis ──► II, resources
 8 deploy into Coyote ──► shell build ──► bitstream
 9 hardware run (cc_benchmark, -c 17) ──► counters, throughput, latency
```

The rule behind all steps: **the module's C++ code is the single source of truth.** The same feature stage
and model run when building the dataset, in ns-3 and on the FPGA. See [model-design.md](model-design.md)
for the design and [ns3-integration.md](ns3-integration.md) for the simulator side.

## Status

| Step | Status |
|---|---|
| 1 Data generation | Works: `tools/ns3_sweep.py` over the `rdma_cc` scenarios, DCQCN with Coyote's parameters, Parquet output |
| 2 Dataset | Works: `modules/ml_general/dataset/build_dataset.py` (replay through the feature preprocessor, interval labels) |
| 3 Training | Pipeline done (`model/train.py`: dataset, splits, sampling, metrics, plots); network and loss: Jolanda's (architecture, asymmetric loss) |
| 4 Conversion | Works (`model/convert.py` + `check_model.py`, bit-exact); `model.hpp` calls the network once `firmware/` exists |
| 5 Module code | Done: feature preprocessor, inference points, log2 action, rate integrator, network call |
| 6 ns-3 closed loop | Build setup exists (`tools/sim_includes.py`); ns-3 CMake hook and `RdmaHw` adapter **TODO** |
| 7 Synthesis | Possible through Coyote's build (below); not run yet |
| 8 Deploy + build | `tools/deploy.py` works; ID 17 registered in Coyote |
| 9 Hardware run | `cc_benchmark -c 17` works; no rate trace export yet |

## 1. Generate training data in ns-3

Details: [data-generation.md](data-generation.md).

ns-3 with the RDMA model and Jolanda's `rdma_cc` scenarios lives in `ns3/simulator/ns-3.39` (her ML mode and
libtorch removed, scenarios configurable from the command line, DCQCN set to Coyote's parameters). Configure
once with `ns3/simulator/ns-3.39/configure.sh`, then:

```
uv run python tools/ns3_sweep.py datagen/sweeps/dcqcn_base.toml
```

runs every combination of scenario, link delay (base RTT), ECN setting and seed in the sweep file in parallel
and writes `out/ns3/<sweep>/<run>/packets.parquet` (the training data: `DATA_TX` rows with DCQCN's rate,
`ACK` rows with RTT and ECN echo), DCQCN state and queue logs, `params.json`, and a `manifest.csv`.

Pitfalls: RTTs of ACKs whose sequence number was not stored are garbage (absolute simulation time), filter
them.

## 2. Build the dataset

```
uv run python modules/ml_general/dataset/build_dataset.py out/ns3/dcqcn_base --coyote ~/git/eth/Coyote
```

Replays each flow's events in order through the module's feature preprocessor (`features/features.hpp`, the
same C++ as in hardware, compiled into `dataset/replay.cpp`) and writes one row per inference point (every
16.4 µs per flow): the 8 features and the label `log2(expert rate at the next point / expert rate now)`.
Output: `out/ml_general/dataset/<sweep>/<run id>.parquet`, `manifest.csv`, `dataset.json`. Details and the
reasoning behind label, inference points and action: [data-generation.md](data-generation.md).

Split train/test **by scenario or run (seed)**, never by random rows.

## 3. Train

```
uv run python modules/ml_general/model/train.py
```

Trains `build_model()` from `model/network.py` with `loss_fn` from `model/loss.py` on the dataset (settings in
`model/train.toml`): splits by run (train, val = held-out seeds, held-out scenarios, held-out link delays),
at most 200,000 rows per scenario, metrics per split that separate the expert's cuts, keeps and increases.
After training, `to_export()` folds the network's input BatchNorm into its first layer and the folded network
is fine-tuned briefly. Output: `out/<module>/train/` (`model.pt` of the folded network, `metrics.json`, plots,
`convert_inputs.npy`). Network and loss are Jolanda's (architecture, asymmetric loss). The network
contract (input `ap_fixed<16,1>`, output y as `ap_fixed<12,2>`) is in [training.md](training.md).

## 4. Convert to HLS

```
uv run python modules/ml_general/model/convert.py
uv run python modules/ml_general/model/check_model.py --coyote ~/git/eth/Coyote
```

Brevitas → QONNX → hls4ml (Vitis backend, `io_parallel`, U55C, 4 ns). Generates the C++ network
`<module>_net()`, checks it bit-exactly against PyTorch on validation feature vectors and its output type,
and installs it into `modules/<module>/model/firmware/` (`--no-install` keeps it in `out/<module>/hls_prj/`).
`model/model.hpp` calls it from then on; `check_model.py` checks that chain against PyTorch too. See
[training.md](training.md) and [convert-output.md](convert-output.md).

## 5. Module code

In `modules/<module>/`: `features/features.hpp` is the feature preprocessor (feature state, update per event,
inference points, the feature vector); `model/model.hpp` runs the network and returns the action (log2 factor);
`cc_ext_<module>.hpp` holds the per-QP state, the rate integrator and the step function that chains them;
`cc_ext_<module>.cpp` is the HLS top (streams, state table). Rules: only use Coyote's interface (`cc_types.hpp`, `rocev2_config.hpp`), its constants instead
of literal values, no `static` state inside the logic.

```
uv run python tools/check_hls.py ml_general --coyote ~/git/eth/Coyote
```

compiles the module with g++ (no Vitis) and runs `modules/ml_general/tests/tb_ml_general.cpp`.

## 6. Test in ns-3 (closed loop)

```
uv run python tools/sim_includes.py ml_general --coyote ~/git/eth/Coyote
```

exports the module's build setup (`out/ml_general/sim/cc_ml.cmake`). In `ns3/` (TODO): include it in
`src/point-to-point/CMakeLists.txt` and add a `cc_mode` (e.g. 12) to `RdmaHw` that turns ACKs/NACKs into
`ccEvent`s, calls the module's step function per QP and applies the rate. Details in
[ns3-integration.md](ns3-integration.md).

Run the same scenarios with mode 12 and with DCQCN (mode 1) and compare throughput, switch queue lengths,
fairness and flow completion times (`fct-*.txt`, `queue-*.csv`). This, not the test MAE, decides whether a
model works.

**DAgger:** log the states the model reaches in closed loop, let DCQCN compute its decision in parallel as a
shadow, add these rows to the dataset (step 2), retrain (step 3). 2–4 rounds.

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
   uv run python tools/deploy.py ml_general --coyote ~/git/eth/Coyote
   ```

   copies the C++ of `modules/ml_general` to `hw/services/network/hls/cc_ext/ml_general` (marker `DEPLOYED.md`; never edit
   the copy).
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

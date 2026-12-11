# cc-ml-modules

ML congestion-control modules for the Coyote RoCE stack. Each module is trained in PyTorch with Brevitas
(quantization-aware), converted to HLS C++ with hls4ml, tested in software and ns-3, and deployed into
Coyote as an external CC module.

## Layout

```
modules/                      one folder per CC module, self-contained (code may be duplicated between modules)
  ml_general/                 EXT_ML_GENERAL, ID 17
    README.md                 what the module is, status
    cc_ext_ml_general.hpp     the module: per-QP state, rate integrator, step function (features -> model -> rate)
    cc_ext_ml_general.cpp     HLS top: Coyote's stream ports and the per-QP state table
    CMakeLists.txt            Coyote build files (used after deployment)
    make.tcl.in
    features/                 feature preprocessor: per-QP feature state, update per ccEvent, model input vector
    model/                    the model
      model.hpp               C++ entry: features -> network -> action
      network.py              network (Brevitas): Jolanda's architecture; build_model(), to_export()
      loss.py                 build_loss(): Jolanda's asymmetric loss (or MSE)
      train.toml              training configuration (dataset, splits, sampling, epochs)
      data.py, evaluate.py    dataset loading and splits; metrics
      plots.py                plots of a training run (out/ml_general/train/plots/)
      train.py                training
      convert.py              hls4ml conversion, checks, installs the network into firmware/
      check_model.py          module C++ (model.hpp + firmware/) vs PyTorch
      firmware/               generated network (hls4ml), created by convert.py
    dataset/
      replay.cpp              runs features/ over a simulation's events (training data)
      build_dataset.py        sweep -> dataset: features at inference points, labels
    tests/
      tb_ml_general.cpp       software testbench (tools/check_hls.py)
      tb_model.cpp            model test (model/check_model.py)
tools/                        work on any module (argument: module name), and data generation
  check_hls.py                compile with g++ and run the testbench, no Vitis needed
  sim_includes.py             build setup for ns-3 (include dirs, CMake snippet)
  deploy.py                   copy the module's C++ into a Coyote checkout
  ns3_sweep.py                run a sweep of ns-3 scenarios, store the logs as Parquet
datagen/sweeps/               sweep files (TOML): scenarios x options to simulate
ns3/                          ns-3 with the RDMA model and the rdma_cc scenarios (Jolanda's ns3_rdma, modified)
src/cc_ml_modules/            shared Python code of the tools and scripts (paths, g++ build environment)
wiki/                         documentation
out/                          generated files, git-ignored: out/<module>/{dataset/, train/, hls_prj/, hls_check/, sim/},
                              out/ns3/<sweep>/<run>/ (simulation data)
```

## Commands

```
uv sync

# Model (per module)
uv run python modules/ml_general/model/train.py                  # -> out/ml_general/train/ (model.pt, metrics.json, plots/)
uv run python modules/ml_general/model/convert.py                # -> modules/ml_general/model/firmware/
uv run python modules/ml_general/model/convert.py --synth        # + Vitis HLS synthesis report
uv run python modules/ml_general/model/check_model.py --coyote ~/git/eth/Coyote   # module C++ vs PyTorch

# Training data (ns-3, DCQCN with Coyote's parameters)
uv run python tools/ns3_sweep.py datagen/sweeps/dcqcn_base.toml     # -> out/ns3/dcqcn_base/

# Dataset (per module): replay a sweep through the module's feature preprocessor
uv run python modules/ml_general/dataset/build_dataset.py out/ns3/dcqcn_base --coyote ~/git/eth/Coyote

# Module C++ (any module)
uv run python tools/check_hls.py ml_general --coyote ~/git/eth/Coyote      # g++ build + testbench
uv run python tools/sim_includes.py ml_general --coyote ~/git/eth/Coyote   # ns-3 build setup
uv run python tools/deploy.py ml_general --coyote ~/git/eth/Coyote         # copy into Coyote
```

## Modules

| Module | Coyote name | ID | Status |
|---|---|---|---|
| [`ml_general`](modules/ml_general/) | `EXT_ML_GENERAL` | 17 | Features, rate integrator, dataset, training and conversion pipeline done; network to be designed (behaves like `EXT_IDENTITY`) |

## Deployment to Coyote

**This repository is the source of truth.** `tools/deploy.py` copies a module's C++ (top, build files,
`features/`, `model/model.hpp`, `model/firmware/`, keeping the folder structure; not `dataset/`) to
`hw/services/network/hls/cc_ext/<module>/` in Coyote. Python, tests and READMEs are not copied. The copy is
replaced on every deploy and carries a `DEPLOYED.md` marker with the source revision; never edit it in
Coyote. Afterwards commit the copy in the network-stack submodule and bump the submodule in Coyote.

The module code includes Coyote's CC interface (`ib_transport_protocol/cc/cc_types.hpp`) through the
include path `<Coyote>/hw/services/network/hls`, so it always builds against the checkout it is used with.

## Rules

- **Only Coyote's interface:** module code uses `cc_types.hpp` and `rocev2_config.hpp` and their constants
  (`MAX_QPS`, `CC_LINE_RATE_MBPS`, …) instead of literal values, no other stack headers.
- **No `static` state in the logic:** state lives in explicit structs passed by reference, so the same code
  runs in HLS, ns-3 and the dataset replay. Only the HLS top keeps a static table.
- **Features must fit the input format** (`ap_fixed<16,1>`, range [-1, 1)): scale them with powers of two,
  identically in the feature preprocessor and the training data.
- **The hls4ml input port type equals the Brevitas input quantizer** (`convert.py`), otherwise float inputs
  are rounded differently and the C++ no longer matches PyTorch bit for bit.

## Documentation

- [`workflow.md`](wiki/workflow.md): end-to-end workflow from ns-3 data to the hardware run, with status
- [`data-generation.md`](wiki/data-generation.md): training data in ns-3: approach, scenario options, sweeps, output
- [`model-design.md`](wiki/model-design.md): RTT invariance, window features and live inference (design)
- [`training.md`](wiki/training.md): training, conversion and integration of the network; the network contract
- [`training-plots.md`](wiki/training-plots.md): what each training plot shows and how to read it
- [`convert-output.md`](wiki/convert-output.md): what `convert.py` produces and how it gets into Coyote
- [`ns3-integration.md`](wiki/ns3-integration.md): which parts of a module run in ns-3, build setup, adapter

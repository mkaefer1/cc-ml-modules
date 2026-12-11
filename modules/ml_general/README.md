# ml_general (EXT_ML_GENERAL, ID 17)

An ML congestion-control model trained scenario agnostic: one model for all traffic patterns, without a
fixed base RTT (see [model-design.md](../../wiki/model-design.md)).

```
ccEvent ─► features/ ───────────────────► model/ ─────────────────► rate integrator ─► ccExtRateUpd
           per-QP feature state             model.hpp: 8 features ->  cc_ext_ml_general.hpp
           update on every event;           firmware/ (hls4ml) ->     rate *= 2^y, clamped to
           every 16.4 us: 8 features        y = log2(rate factor)     [10 Mb/s, line rate]
```

| Part | Files | Status |
|---|---|---|
| Feature preprocessor | `features/features.hpp` | Done: base-RTT tracker, RTT and ECN EWMAs, 8 features in `ap_fixed<16,1>`, inference point every 4096 cycles |
| Model C++ entry | `model/model.hpp` | Calls the hls4ml network from `firmware/` if it exists (`__has_include`), else y = 0 |
| Module (state, integrator, step) | `cc_ext_ml_general.hpp` | Done: rate in Mb/s with 16 fraction bits, `rate *= 2^y` (table + interpolation), clamping |
| HLS top (ports, state table) | `cc_ext_ml_general.cpp` | Done, not synthesized yet (II must be ≤ 9) |
| Dataset | `dataset/replay.cpp`, `dataset/build_dataset.py` | Done: replay through the feature preprocessor, interval labels (16.2 M rows from `dcqcn_base`) |
| Training and conversion | `model/train.py`, `data.py`, `evaluate.py`, `convert.py`, `check_model.py`, `train.toml` | Done: splits by run, sampling, metrics, bit-exact conversion and module check ([training.md](../../wiki/training.md)) |
| Network and loss | `model/network.py`, `model/loss.py` | Jolanda's architecture (8 → BN → 128 → 64 → 32 → 1, BN folded after training) and asymmetric loss; no network installed |
| Tests | `tests/tb_ml_general.cpp`, `tests/tb_model.cpp` | Module: top, log2, inference points, features, integrator (with or without network); model vs PyTorch |
| Coyote build files | `CMakeLists.txt`, `make.tcl.in` | Pick up `model/firmware/*.cpp` once it exists |

Until a network is converted into `model/firmware/`, the model returns y = 0 and the module behaves like
`EXT_IDENTITY` (line rate after INIT, never throttles), with the feature preprocessor already running. Label, inference points, action and
features are explained in [data-generation.md](../../wiki/data-generation.md).

Each step's commands are in the [repository README](../../README.md); the whole flow in
[workflow.md](../../wiki/workflow.md).

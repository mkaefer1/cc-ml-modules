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
| Model C++ entry | `model/model.hpp` | Action type `ap_fixed<12,2>` (log2 factor); network call TODO, returns y = 0 |
| Module (state, integrator, step) | `cc_ext_ml_general.hpp` | Done: rate in Mb/s with 16 fraction bits, `rate *= 2^y` (table + interpolation), clamping |
| HLS top (ports, state table) | `cc_ext_ml_general.cpp` | Done, not synthesized yet (II must be ≤ 9) |
| Dataset | `dataset/replay.cpp`, `dataset/build_dataset.py` | Done: replay through the feature preprocessor, interval labels (16.2 M rows from `dcqcn_base`) |
| Network | `model/network.py`, `train.py`, `convert.py` | Toy MLP on synthetic data; to be adapted to the dataset (8 inputs, output y) |
| Testbench | `tests/tb_ml_general.cpp` | Top, Mitchell log2, inference points, feature values, integrator |
| Coyote build files | `CMakeLists.txt`, `make.tcl.in` | Pick up `model/firmware/*.cpp` once it exists |

Until the network exists, the model returns y = 0 and the module behaves like `EXT_IDENTITY` (line rate after
INIT, never throttles), with the feature preprocessor already running. Label, inference points, action and
features are explained in [data-generation.md](../../wiki/data-generation.md).

Each step's commands are in the [repository README](../../README.md); the whole flow in
[workflow.md](../../wiki/workflow.md).

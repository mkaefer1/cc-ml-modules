# ml_general (EXT_ML_GENERAL, ID 17)

An ML congestion-control model trained scenario agnostic: one model for all traffic patterns, without a
fixed base RTT (see [model-design.md](../../wiki/model-design.md)).

```
ccEvent ─► features/ ─────────────► model/ ───────────────► rate integrator ─► ccExtRateUpd
           per-QP feature state       model.hpp: features ->   cc_ext_ml_general.hpp
           update on every event,     firmware/ (hls4ml) ->    clamp to [min, line rate]
           decides inference points   action
```

| Part | Files | Status |
|---|---|---|
| Module (state, integrator, step) | `cc_ext_ml_general.hpp` | Done; integrator waits for the action encoding |
| HLS top (ports, state table) | `cc_ext_ml_general.cpp` | Done, not synthesized yet (II must be ≤ 9) |
| Feature preprocessor | `features/features.hpp` | Scaffold: ACK count and last ACK timestamp |
| Model C++ entry | `model/model.hpp` | Scaffold: never asks for a rate change |
| Network | `model/network.py`, `train.py`, `convert.py` | Toy MLP on synthetic data (`dataset.py`), not installed into `firmware/` |
| Testbench | `tests/tb_ml_general.cpp` | INIT, ignored signals, no change on ACKs |
| Coyote build files | `CMakeLists.txt`, `make.tcl.in` | Pick up `model/firmware/*.cpp` once it exists |

Until features and model exist, the module behaves like `EXT_IDENTITY`: line rate after INIT, never throttles.

Each step's commands are in the [repository README](../../README.md); the whole flow in
[workflow.md](../../wiki/workflow.md).

# ml_general (EXT_ML_GENERAL, ID 17)

An ML congestion-control model trained scenario agnostic: one model for all traffic patterns, without a
fixed base RTT (see [model-design.md](../../wiki/model-design.md)), by imitation of DCQCN.

```
ccEvent ─► feature set general_v1 ──────► model.hpp ───────────────► rate integrator ─► ccExtRateUpd
           per-QP feature state             8 features ->             rate *= 2^y, clamped to
           update on every event;           firmware/ (hls4ml) ->     the action range and
           every 16.4 us: 8 features        y = log2(rate factor)     [10 Mb/s, line rate]
```

| Part | Files | Status |
|---|---|---|
| Definition | `module.toml` | ID 17, feature set `general_v1`, action range [-1, 0.25] |
| Module (state, step) | `module.hpp` | Done: per-QP state, feature set -> model -> rate integrator |
| Model C++ entry | `model.hpp` | Calls the hls4ml network from `firmware/` if it exists (`__has_include`), else y = 0 |
| Network and loss | `network.py`, `loss.py` | Jolanda's architecture (8 → BN → 128 → 64 → 32 → 1, BN folded after training) and asymmetric loss |
| Training configuration | `train.toml` | Dataset `out/datasets/general_v1/dcqcn_base`, splits, sampling, Jolanda's optimizer and loss settings |
| Network | `firmware/` | First trained network installed (val MAE 0.0097, bit-exact) |
| Tests | `tests/tb_ml_general.cpp` | HLS top (INIT, unknown QPs, updates with the network), configuration |

Shared parts (in the repository, not in this folder): the feature set
(`include/cc_ml/features/general_v1.hpp`), the rate integrator (`include/cc_ml/rate_integrator.hpp`), the
generated HLS top and build files (`cc_ml/coyote/templates/`), dataset, training and conversion (`cc_ml/`). The
HLS top is not synthesized yet (II must be ≤ 9).

Without `firmware/`, the model returns y = 0 and the module behaves like `EXT_IDENTITY` (line rate after INIT,
never throttles), with the feature set already running. Label, inference points, action and features are
explained in [data-generation.md](../../wiki/data-generation.md).

Each step's commands are in the [repository README](../../README.md); the whole flow in
[workflow.md](../../wiki/workflow.md).

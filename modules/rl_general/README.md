# rl_general (EXT_RL_GENERAL, ID 18)

A congestion-control policy for all traffic patterns, trained with **reinforcement learning**: the same structure
as [`ml_general`](../ml_general/) (feature set `general_v1`, log2 action, rate integrator), so the two differ only
in how the network is trained and are directly comparable on the FPGA.

```
ccEvent ─► feature set general_v1 ──────► model.hpp ───────────────► rate integrator ─► ccExtRateUpd
           per-QP feature state             8 features ->             rate *= 2^y, clamped to
           update on every event;           actor (firmware/) ->      the action range and
           every 16.4 us: 8 features        y = log2(rate factor)     [10 Mb/s, line rate]
```

| Part | Files | Status |
|---|---|---|
| Definition | `module.toml` | ID 18, feature set `general_v1`, action range [-1, 0.25] (as `ml_general`) |
| Module (state, step) | `module.hpp` | Done: per-QP state, feature set -> model -> rate integrator |
| Model C++ entry | `model.hpp` | Calls the actor from `firmware/` if it exists (`__has_include`), else y = 0 |
| Actor | `network.py` | 8 → 64 → 32 → 1, 8-bit weights and activations, no BatchNorm (training form = export form) |
| Behaviour cloning | `loss.py`, `train.toml` | MSE (or Huber) on `out/datasets/general_v1/dcqcn_base`: the starting policy |
| Reinforcement learning | — | **TODO:** ns-3 environment (closed loop through `rl_general::step`), reward, PPO |
| Network | `firmware/` | None yet |
| Tests | `tests/tb_rl_general.cpp` | HLS top (INIT, unknown QPs, updates with a network), configuration |

Until a policy exists, the module behaves like `EXT_IDENTITY` (line rate after INIT, never throttles), with the
feature set already running.

## Training plan

1. **Behaviour cloning** (works): `uv run ccml train rl_general` imitates DCQCN on the shared dataset, like
   `ml_general` but with the smaller actor. Checked with a short run (2 epochs): `ccml convert`, `ccml check-model`
   and `ccml check-hls` with the network are bit-exact; that network was not kept.
2. **Reinforcement learning** (to do): PPO in ns-3, starting from the behaviour-cloning actor.
   - Environment: the ns-3 `RdmaHw` adapter (see [ns3-integration.md](../../wiki/ns3-integration.md)) with the
     module's step function. At every inference point the policy acts; the quantized actor in the loop keeps
     training and hardware identical.
   - Policy for training: `network.py`'s actor as the mean, plus a learned log standard deviation (exploration);
     a critic on the same features (training only, never converted).
   - Reward per interval: throughput minus penalties for queueing delay (RTT above the base RTT) and ECN marks,
     e.g. `log(rate) − a·max(0, rtt/base_rtt − 1) − b·ecn_share`; weights to be tuned on the `rdma_cc` scenarios.
   - Only the actor goes through `ccml convert`; the action range clamps it like any module.

Shared parts, commands and the whole flow: [repository README](../../README.md), [workflow.md](../../wiki/workflow.md).

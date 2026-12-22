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
| Networks | `network.py` | Actor 8 → 32 → 16 → 1 (Brevitas, 8-bit weights and activations, no BatchNorm); float policy and critic of the same shape for RL |
| Reinforcement learning | `rl.toml` | PPO in ns-3 (`ccml rl`): environment ranges, reward weights, PPO settings, eval cases. Short runs work; long runs and reward tuning to do |
| Behaviour cloning | `loss.py`, `train.toml` | MSE on `out/datasets/general_v1/dcqcn_base`: optional starting policy (`ccml rl --init bc`) |
| Network | `firmware/` | Not committed yet: generate it with the pipeline below. A short local run (80 float rounds + 30 quantization-aware rounds, `lat1_bc`) beats `ml_general` on most single-link cases but collapses below 20G (outside training); a network is committed after a cluster run |
| Tests | `tests/tb_rl_general.cpp` | HLS top (INIT, unknown QPs, updates with a network), configuration |

Without `firmware/` the module behaves like `EXT_IDENTITY` (line rate after INIT, never throttles), with the
feature set running.

## Training

```
uv run ccml sim                                  # once: compile the modules into ns-3
uv run ccml train rl_general                     # behaviour cloning of DCQCN on the dataset: the starting actor
uv run ccml rl rl_general                        # PPO -> out/rl_general/rl/main/ (policy.mlp, log.csv, eval.csv)
uv run ccml rl-plots rl_general                  # training-history plots -> out/rl_general/rl/main/plots/
uv run ccml rl-eval rl_general                   # policy vs network vs DCQCN: cases, trained + held-out scenarios, plots
uv run ccml rl-export rl_general                 # distill the policy into the actor -> out/rl_general/train/model.pt
uv run ccml rl-qat rl_general                    # PPO fine-tuning of that quantized actor, installs it
uv run ccml convert rl_general                   # -> firmware/, then check-model, check-hls
uv run ccml sim && uv run ccml rl-eval rl_general --cc dcqcn,network,policy,qat   # the firmware in closed loop
```

- **Environment:** a mixture. 60 % of the episodes are the `rdma_cc` scenarios of the behaviour-cloning dataset
  (incast, many-to-many, all-to-all, rings, elephants and mice, bursts, load phases, senders leaving) with link
  delays of 0.5–5 µs; 40 % are `rdma_rl_link`, one flow over a bottleneck of 5–100 Gb/s with link delay 0.5–5 µs,
  30 % of them with capacity changes. Random ECN thresholds and start rates, 64-packet window as Coyote, PFC on.
  Held out as in behaviour cloning: `rdma_ml`, `rdma_ml2` and the 10 µs link delay.
- **In the loop:** this module's own C++ (features, inference every 16.4 µs, action clamp, rate integrator);
  only the model is the float policy being trained.
- **Start:** the behaviour-cloned actor (`ccml train rl_general` first), 3 rounds of critic warm-up.
- **Reward:** log2(throughput / 100G) − 1.0 × (RTT / base RTT − 1) − 0.67 × NAK fraction, per QP. No bottleneck
  rate needed (the scenarios have none that is known), proportionally fair among flows. Aurora's normalized
  latency weight (0.18) was too weak: PFC caps the queue, and PPO kept line rate.
- **Export:** the float policy's mean is distilled into the quantized actor, then PPO fine-tunes that actor with
  ns-3 running it exactly as the FPGA will (quantization-aware); it goes through `ccml convert` like any network.

All details: [rl-training.md](../../wiki/rl-training.md). How `rl_general` relates to Aurora (features, decision
interval, reward, network): [rl-aurora-comparison.md](../../wiki/rl-aurora-comparison.md).
Shared parts, commands and the whole flow: [repository README](../../README.md), [workflow.md](../../wiki/workflow.md).

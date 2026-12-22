# Reinforcement learning of a module (PPO in ns-3)

How `ccml rl` trains a module's policy (first user: `rl_general`), what the pieces are, and how a trained policy
gets onto the FPGA. The design orients at Aurora (Jay et al., ICML 2019) without copying it; the differences and
why are in [rl-aurora-comparison.md](rl-aurora-comparison.md). The simulator side (CC mode 12, decision log,
scenario options) is in [ns3-integration.md](ns3-integration.md).

## Overview

```
              ┌──────────────────── one round ─────────────────────┐
policy.mlp ──►│ ns-3 rdma_rl_link × episodes_per_round, in parallel │──► decisions.bin per episode
(float MLP)   │ module C++ (features, clamp, rate integrator) with  │        │
              │ the policy as model, actions sampled around its mean │        ▼
              └─────────────────────────────────────────────────────┘   transitions + rewards
      ▲                                                                       │
      └──────────── PPO update (policy, critic) ◄── GAE advantages ◄──────────┘

after training:  ccml rl-export (distill the float mean into the quantized actor)
                 → ccml rl-qat (the same loop, the quantized actor as policy.mlp: quantization-aware fine-tuning)
                 → ccml convert → check-model, check-hls → ccml sim + rl-eval (firmware in closed loop) → deploy
```

Three stages, only the last two quantization-aware: **PPO** trains a float policy (stable small steps, cheap);
**rl-export** distills its mean into the module's Brevitas actor; **rl-qat** continues PPO with that actor as the
mean, so the rollouts run exactly the network that becomes firmware and PPO repairs what quantization changed.

- **Environment:** a mixture of two kinds of episodes (`env.scenario_share`, 0.6 for `rl_general`):
  - **randomized single links** (`rdma_rl_link`): one long RDMA WRITE flow (or several) over a bottleneck whose
    rate (5–100G), link delay, ECN thresholds and start rate are drawn from the ranges of `rl.toml [env]`; 30 %
    of them change the bottleneck rate once or twice during the episode. About 400 decisions (6.6 ms simulated,
    well under a second of CPU);
  - **the `rdma_cc` scenarios of the behaviour-cloning dataset** (`[scenarios]`): incast, many-to-many,
    all-to-all, rings, elephants and mice, synchronized bursts, load phases, senders leaving; with a link delay of
    0.5–5 µs and ECN settings from the ranges. 9–80 QPs over 50–350 ms, 0.5k–90k decisions in 0.1–3.5 s of CPU;
    a random 2048 of them (segments of 256) enter the round, so a round holds many scenarios.

  The test split of behaviour cloning is held out: `rdma_ml`, `rdma_ml2` and the 10 µs link delay are never
  trained on, and `ccml rl-eval` reports them (`[[eval.scenarios]]`).
- **Agent:** the module's own C++ runs in the loop: feature set, inference points (every 16.4 µs), the action
  clamp and the rate integrator. Only the model is replaced: ns-3 evaluates the float policy from `policy.mlp`
  and samples y ~ Normal(mean, σ). In the float stage the network is a float MLP; in the fine-tuning stage it is
  the quantized actor with its fixed-point formats, i.e. exactly the decisions the FPGA will make.
- **Action:** y = log2(rate factor), the module's action (Aurora: a multiplicative rate change too).
- **Observation:** the module's feature vector (8 features of `general_v1`). No history stack, no delivery
  rate (option A of [rl-aurora-comparison.md](rl-aurora-comparison.md)).
- **Reward:** per decision interval, from the statistics of the interval that follows the decision: log2 of
  the throughput minus latency, loss and ECN penalties (`utility`), which needs no knowledge of the bottleneck.
- **Start:** the behaviour-cloned actor (`ccml train rl_general`: the same 8 → 32 → 16 → 1 network imitating
  DCQCN on the whole dataset sweep), then critic warm-up rounds.

## Commands

```
uv run ccml sim                                  # compile the modules into ns-3 (once, and after adding one)
uv run ccml rl rl_general                        # PPO, run "main" -> out/rl_general/rl/main/
uv run ccml rl rl_general --resume               # continue after a stop
uv run ccml rl rl_general --run lat03 --set reward.latency=0.3     # a variant as its own run
uv run ccml rl rl_general --init bc              # start from the behaviour-cloned actor (ccml train rl_general)
uv run ccml rl rl_general --toy --rounds 30      # test the loop on a Python link model, no ns-3 (seconds)
uv run ccml rl-plots rl_general --run lat03      # training-history plots -> out/rl_general/rl/lat03/plots/
uv run ccml rl-plots rl_general --qat            # the same for the fine-tuning (main/qat/plots/)

uv run ccml train rl_general                     # behaviour cloning: the starting actor (full dataset; cluster)
uv run ccml rl-eval rl_general                   # policy vs network vs DCQCN on [[eval.cases]] and [[eval.scenarios]]
uv run ccml rl-eval rl_general --only scenarios  # only the rdma_cc scenarios (held out and trained)
uv run ccml rl-eval rl_general --cc dcqcn,module:ml_general,policy --name compare

uv run ccml rl-export rl_general                 # distill -> out/rl_general/train/model.pt
uv run ccml rl-qat rl_general                    # fine-tune it with PPO -> out/rl_general/rl/main/qat/, installs it
uv run ccml convert rl_general && uv run ccml check-model rl_general && uv run ccml check-hls rl_general
uv run ccml sim && uv run ccml rl-eval rl_general --cc dcqcn,network,policy,qat  # firmware in closed loop
uv run ccml deploy rl_general                    # then Coyote's build; on the FPGA: cc_benchmark -c 18
```

Options of `ccml rl`: `--rounds`, `--jobs` (parallel simulations, default all cores), `--set section.key=value`
(any value of `rl.toml`, TOML syntax), `--force` (delete the run), `--keep-rollouts` (keep the simulations'
folders for inspection), `--no-build`. `ccml rl-qat` takes `--run` (the float run to continue), `--rounds`,
`--set qat.lr=...`, `--resume`, `--force`, `--actor FILE` (another starting actor) and `--no-install`.

## Configuration (`modules/<module>/rl.toml`)

| Section | Keys | Default (rl_general) |
|---|---|---|
| top | `seed`, `init` (`scratch` / `bc`) | 0, bc |
| `[policy]` | `log_std_init`, `log_std_min`, `critic_context` | −1.5 (σ = 0.22), −4, true |
| `[env]` | `scenario_share`, `max_steps_per_episode`, `segment` | 0.6, 2048, 256 |
| `[env]`, single links | `decisions`, `bottleneck_gbps`, `link_delay_us`, `init_rate_frac`, `window_pkts`, `senders`, `start_gap_us`, `capacity_change_prob`, `capacity_changes` | 400, [5, 100], [0.5, 5], [0.3, 1.5], 64, 1, [0, 0], 0.3, [1, 2] |
| `[env]`, both | `kmin_kb`, `kmax_factor`, `pmax` | [20, 100], [2, 5], [0.1, 0.5] |
| `[scenarios]` | `train`, `held_out`, `link_delays_us` (one drawn per episode), `held_out_link_delays_us`, `init_rate_frac` (of line rate) | 9 scenarios, `rdma_ml` + `rdma_ml2`, [0.5, 1, 2, 5], [10], [0.3, 1] |
| `[reward]` | `kind` (`utility` / `capacity`), `throughput`, `latency`, `loss`, `ecn`, `fairness` (capacity only), `latency_cap`, `floor` (utility) | utility, 1, 1.0, 0.67, 0, 0, 20, 2^-10 |
| `[ppo]` | `rounds`, `steps_per_round`, `gamma`, `lam`, `clip`, `entropy`, `value_coef`, `epochs`, `minibatch`, `lr`, `critic_lr`, `max_grad_norm`, `target_kl`, `critic_warmup_rounds` | 500, 16384, 0.99, 0.95, 0.2, 0.01, 0.5, 4, 2048, 1e-3, 1e-3, 0.5, 0.05, 3 |
| `[run]` | `jobs`, `checkpoint_every`, `eval_every`, `obs_buffer` | 0 (all cores), 10, 25, 200000 |
| `[qat]` | `rounds`, `lr`, `target_kl`, `critic_warmup_rounds`, `log_std` (`run` or a number), `checkpoint_every`, `eval_every` | 30, 1e-4, 0.02, 0, run, 5, 10 |
| `[[eval.cases]]` | `name`, `bottleneck`, `link_delay`, optional `init_rate_frac`, `kmin_kb`, `kmax_kb`, `pmax`, `senders`, `start_gap_us`, `capacity`, `sim_stop_ms` | 8 cases, below |
| `[[eval.scenarios]]` | `name`, `scenario`, `link_delay_us`, optional `kmin_kb`, `kmax_kb`, `pmax`, `seed`, `sim_stop_ms` | 5 cases, below |

A range `[lo, hi]` is drawn uniformly per episode; a single number is fixed. `ccml rl` refuses combinations that
cannot work: `reward.kind = capacity` with scenarios or capacity changes, a scenario or link delay that is both
trained on and held out. The network sizes are in the module's
`network.py` (`build_policy`, `build_critic`; `rl_general`: 8 → 32 → 16 → 1, ReLU).

## The pieces (`cc_ml/rl/`)

| File | What |
|---|---|
| `policy.py` | `GaussianPolicy` (float MLP mean, learned `log_std`), `QuantPolicy` (the Brevitas actor as mean), `Critic`; the file ns-3 reads: `write_mlp` (version 1, float) / `write_qmlp` (version 2, with fixed-point formats), `read_mlp`, `mlp_file_forward` (reference of ns-3's forward pass); `copy_actor_into` (warm start from the Brevitas actor) |
| `config.py` | `rl.toml` with defaults; `--set` overrides |
| `env.py` | `EpisodeSpec` (a single link, sampled or from an eval case), `ScenarioSpec` (an `rdma_cc` scenario), `sample_spec` (the mixture), `Controller` (DCQCN, a module's network, a policy file), `run_episode` (one ns-3 process), `build` (every scenario the configuration uses) |
| `transitions.py` | reads `decisions.bin` into per-QP trajectories |
| `reward.py` | reward terms of an interval |
| `rollout.py` | a round: episodes in parallel (threads around processes), rewards, segments of scenario episodes, summary |
| `ppo.py` | GAE and the clipped-surrogate update |
| `train.py` | `ccml rl` and `ccml rl-qat`: the shared loop, `log.csv`, TensorBoard (if installed), checkpoints, resume, periodic eval; `install_actor` |
| `evaluate.py` | `ccml rl-eval`: single-link metrics from `samples.csv` and plots; scenario metrics and plots from the scenario logs |
| `plots.py` | `ccml rl-plots`: training-history plots from `log.csv`, `eval.csv`, `eval_scenarios.csv` |
| `export.py` | `ccml rl-export`: distillation into the quantized actor |
| `toy.py` | a fluid model of a bottleneck, to test the loop without ns-3 |

### Transitions

`decisions.bin` holds one record per decision with the decision (features, mean, action as sampled, rate before)
and the statistics of the interval that ended with it. Decision i's reward comes from record i + 1. Per QP the
decisions form a trajectory; its last decision is dropped when the simulation ends in its interval (cut short),
and PPO then bootstraps from the value of the last state ("truncated"). A finished flow ends the trajectory
("terminal", no bootstrap). With several senders every QP is its own trajectory: multi-agent training with one
shared policy (parameter sharing), each agent rewarded for its own flow.

A scenario episode is far larger than a round should take from one simulation. Rewards are computed on the whole
trajectories (the latency term needs each QP's RTT history), then the trajectories are cut into segments of
`env.segment` decisions and random segments up to `env.max_steps_per_episode` are kept. A segment that does not
end its trajectory is truncated: PPO bootstraps from the value of the following state, so nothing is biased, only
fewer of a scenario's decisions are used. Simulations are cheap (seconds), the update is what costs.

### Reward

Two kinds (`reward.kind`). `utility`, the default of `rl_general`:

```
r = throughput · log2(max(thr, floor)) − latency · lat − loss · nak − ecn · ecn_frac

thr       acked bytes / interval / line rate (100G)
lat       mean RTT of the interval / base RTT − 1, clipped to latency_cap (no RTT sample: the previous one);
          base RTT: the link's (rdma_rl_link), else the QP's smallest RTT sample of the episode
nak       NAKs / (ACKs + NAKs)
ecn_frac  ECN echoes / ACKs
```

`capacity`, the earlier single-link reward (the `lat1_bc` run used it):

```
r = throughput · thr − latency · lat − loss · nak − ecn · ecn_frac − fairness · |thr − 1/n|

thr       acked bytes / interval / capacity, capacity = min(bottleneck, window / base RTT)
n         flows sending at the decision (from the start gap)
```

**Why the utility for the scenarios.** `capacity` divides by the bottleneck rate, known exactly on one link. In
an incast, all-to-all or with flows coming and going, a flow's ideal share changes all the time and depends on the
topology. The logarithm needs no capacity: a relative change of the rate is worth the same on every link (+10 %
throughput = +0.14, at 5G as at 100G), and flows that each maximize log throughput share a bottleneck
proportionally fair (the utility of PCC Vivace, and the sense of Copa's and Remy's objectives). Using the QP's
smallest RTT as its base is what Copa and Vivace do. Above the bottleneck rate the throughput no longer grows but
the queue does, so the optimum is still "hold the rate at capacity". The values are negative (log2 of a share
of 100G, e.g. −3.2 for a ninth); only differences matter, the critic learns the level.

**Caveat (not tested yet):** every agent is rewarded for its own flow. A flow that takes more than its share
gains log throughput and pays the latency it causes, but not the throughput it takes from the others; selfish
agents can settle on more queue than a cooperative optimum. If the scenario evaluation shows that, add a shared
term (e.g. the mean reward of the episode's flows).

Aurora's reward is 10 · throughput − 1000 · latency − 2000 · loss (packets/s, s, fraction). Normalizing
throughput by the capacity and latency by the base RTT, and dividing by the throughput weight, gives about
1 / 0.18 / 0.67 (see [rl-aurora-comparison.md](rl-aurora-comparison.md)); `rl_general` uses latency 1.0 (below).
The capacity uses the window limit: with Coyote's 64-packet window a flow cannot fill a link whose BDP is larger,
and the policy should not be punished for that.

**PFC caps the queue.** The fabric is lossless: a flow above the bottleneck rate fills the queue until PFC pauses
the sender (about 80 KB in `rdma_rl_link`), it never loses packets. So "always line rate" costs only latency, and
the latency weight alone decides how much queue the policy trades for throughput. With 0.18 PPO settled on
"always line rate" (next section); with 1.0 it learned to hold the rate at capacity. Compare weights as separate
runs (`--run lat05 --set reward.latency=0.5`) with `ccml rl-eval`.

### PPO

Per round: write `policy.mlp`, run enough episodes for `steps_per_round` decisions (a single link gives about
`decisions`, a scenario `max_steps_per_episode`; 12 per round for `rl_general`), then

1. **Advantages (GAE):** the critic's values V(s) of every state, δ = r + γ V(s') − V(s), advantages as the
   λ-weighted sum of δ per trajectory (γ 0.99: a horizon of about 100 decisions = 1.6 ms), returns = A + V.
2. **Update:** `epochs` passes over the round's data in minibatches. Policy loss: the clipped surrogate
   −min(ρA, clip(ρ, 1 ± ε)A) with ρ = π_new(y|s) / π_old(y|s), minus `entropy` × entropy; the old
   probabilities come from the logged mean and the round's σ (the policy ns-3 actually ran). Critic: MSE to the
   returns (own optimizer). Advantages are normalized per round. A round stops its epochs early if the mean
   approximate KL exceeds `target_kl`.
3. `log_std` is learned (state-independent) and kept ≥ `log_std_min`.

The critic is asymmetric when `critic_context` is on: besides the features it gets the episode's bottleneck rate
(/ 100G; 0 in a scenario, where none is known, which also tells the critic the episode kind) and base RTT
(/ 20 µs; in a scenario the median of its QPs' smallest RTTs), which the policy never sees. That only reduces the variance of the advantages;
the actor stays what the FPGA runs.

`critic_warmup_rounds` trains only the critic for the first rounds: useful with `--init bc`, where a random critic
would otherwise push a good starting policy around with noise.

### Run folder (`out/<module>/rl/<run>/`)

| File | What |
|---|---|
| `config.json` | the merged configuration (a resumed run keeps it) |
| `log.csv` | per round: episodes, steps, failures, mean reward, episode return, reward terms (thr, lat, ecn, nak), action mean and spread, policy and value loss, entropy, approximate KL, clip fraction, explained variance, σ, times |
| `eval.csv`, `eval_scenarios.csv` | every `eval_every` rounds: the deterministic policy on `[[eval.cases]]` and on `[[eval.scenarios]]` |
| `policy.mlp`, `policy_<round>.mlp` | the latest policy, and one per checkpoint |
| `checkpoint.pt` | policy, critic, optimizers, random states, round: `--resume` |
| `obs_buffer.npy` | the newest states seen in rollouts (`rl-export` distills on them) |
| `failures.jsonl` | episodes whose simulation failed, with the last output lines |
| `plots/` | training-history plots (below), redrawn at every checkpoint and evaluation; `ccml rl-plots` redraws them |
| `tb/` | TensorBoard logs (`uv run --with tensorboard tensorboard --logdir out/rl_general/rl`) |

What to watch in `log.csv`: **reward** and **episode_return** rising; **explained_variance** of the critic
towards 0.5–0.9 (near 0 means the advantages are noise); **approx_kl** around 0.005–0.02 (much larger: lower `lr`);
**log_std** slowly falling (exploration shrinking); **throughput** and **latency** for the trade-off.

### Training-history plots (`plots/`, `ccml rl-plots`)

| File | What | Look for |
|---|---|---|
| `training_reward.png` | reward per decision; its terms throughput, latency, ECN and NAK share; the actions (mean ± std, the std includes the exploration noise) | reward rising while the latency term rises too: throughput bought with queueing (raise `reward.latency`) |
| `training_ppo.png` | approximate KL (with `target_kl`), explained variance, σ, clip fraction, value and policy loss, failed episodes, seconds per round | KL constantly at `target_kl`: `lr` too high; explained variance near 0 after the warm-up: advantages are noise; σ collapsing early: too little exploration |
| `eval_cases.png` | the periodic evaluation on `[[eval.cases]]`: utilization, mean and p99 queueing delay per case | the best checkpoint (high utilization, no growing queue); cases that get worse |
| `eval_scenarios.png` | the periodic evaluation on `[[eval.scenarios]]`: median and p99 FCT slowdown, goodput, p99 queue, finished flows per case; held-out cases dashed | a widening gap between trained and held-out cases (overfitting); fewer finished flows (slowdowns then look better than they are) |

Per-round values are noisy, as every round draws other episodes: they are drawn thin, with a moving average over
about a twentieth of the rounds. Critic-only warm-up rounds are shaded. The evaluation values are comparable
between evaluations (same cases, deterministic policy). The plots need only the CSV files, so `ccml rl-plots`
also works on a copy of a run folder, e.g. on a laptop after `rsync` from the cluster.

## Evaluation (`ccml rl-eval`)

Every controller runs every case of `[[eval.cases]]` once, deterministically (the policy's mean), with the same
seed. Metrics from the scenario's `samples.csv` after a warm-up (`--warmup-us`, 500):

| Metric | What |
|---|---|
| `utilization` | delivered / what the bottleneck could deliver (follows capacity changes) |
| `throughput_gbps` | delivered, all senders |
| `queue_delay_us`, `queue_delay_p99_us`, `queue_max_kb` | bottleneck queue / rate |
| `rtt_us` | mean of the senders' RTT samples |
| `jain` | Jain's index of the senders' throughputs |

Default cases of `rl_general`: inside the training ranges (40G/2 µs, 100G/1 µs, 25G/4 µs starting low, 10G),
outside them (3G, 10 µs link delay), a capacity drop 100 → 25 → 100 Gb/s, and four staggered flows on 100G.
Output: `out/<module>/rl_eval/<name>/results.csv` and `plots/<case>.png` (sum of sending rates and queue over
time).

**Scenarios (`[[eval.scenarios]]`).** The same controllers on `rdma_cc` scenarios, with the scenario's own logs
(`--logs` on; the training runs them with `--logs=false`, without the ~300 MB of queue, packet and DCQCN CSVs):

| Metric | What |
|---|---|
| `fct_slowdown_p50`, `_p99`, `_mean` | flow completion time / the flow's ideal FCT alone on the network |
| `goodput_gbps` | bytes of the finished flows / first start to last completion |
| `queue_mean_kb`, `queue_p99_kb`, `queue_max_kb` | the largest switch queue at each sample (every 0.5 µs) |
| `flows`, `unfinished_vs_best` | finished flows (the logs list no others), and how many fewer than the controller that finished most |
| `stopped_flows` | flows the scenario stopped before they finished (`rdma_dynamic`, `rdma_all_to_all` between phases or waves) |

Slowdowns and goodput cover the finished flows only: compare them only between controllers with the same
`unfinished_vs_best` (0). Stopped flows appear in the FCT log with size 0 and the time until the stop; they are
left out, since their "slowdown" (thousands) says nothing about the controller. Default scenarios of
`rl_general`: the held-out `rdma_ml` and `rdma_ml2` (2 µs), incast and load phases at the held-out 10 µs, and
every training scenario at 2 µs (a training delay), so trained and held-out behaviour can be compared. Output:
`scenarios.csv`; `--only scenarios` / `--only cases` runs one part.

Each scenario case also gets two plots in `plots/`, all controllers in each:

- `scenario_<case>.png`, over time: the sum of the sending rates (the decisions), the acknowledged throughput
  (goodput), the largest switch queue, the mean RTT and the share of ACKs with an ECN echo. Shows standing queues,
  oscillation and slow ramps.
- `scenario_<case>_flows.png`: the distribution (CDF) of the flow completion slowdown, slowdown against flow size,
  and per controller every QP's sending rate over time. Shows unfair or starved flows and which flows suffer.

The scenarios name their logs differently; `read_scenario_logs` recognizes them by their header. The plots need
the logs only while `rl-eval` runs: the simulation folders are deleted afterwards unless `--keep-runs`.

## From the float policy to the FPGA

1. **Distill:** `ccml rl-export` trains the module's Brevitas actor (`network.build_model()`,
   quantization-aware) to output the float policy's mean, clamped to the action range, on the states of the run's
   last rollouts. It reports the error in log2 units (one action step is 2^-10 ≈ 0.001) and saves
   `out/<module>/train/model.pt` and `convert_inputs.npy`, exactly what `ccml convert` reads after supervised
   training.
2. **Fine-tune (quantization-aware RL):** `ccml rl-qat` continues the run in `<run>/qat/` with
   - the exported actor as the policy's mean (`QuantPolicy`), the run's σ and the run's critic (so no critic
     warm-up),
   - the run's environment and reward, PPO with a smaller learning rate and KL target (`[qat]`),
   - the policy file in version 2: weights and biases on their grids, and per layer the output quantizer
     (scale, integer range). ns-3 rounds (half to even) and saturates exactly like Brevitas, so the rollouts run
     the converted network (checked: ns-3's means equal Brevitas' on every decision, and the hls4ml firmware
     behaves identically in closed loop).

   Gradients pass through Brevitas' quantizers (straight-through estimator); the activation scales stay
   learnable powers of two, and since the file carries the formats, a changed format needs no rebuild. At the
   end the actor is installed as `out/<module>/train/model.pt` (`metrics.json` names the source), with
   `convert_inputs.npy` from the rollouts' states.
3. `ccml convert`, `ccml check-model`, `ccml check-hls`: as for any network, bit-exact.
4. **Closed loop with the firmware:** `ccml sim` (needed for a module's first network), then `ccml rl-eval --cc
   dcqcn,network,policy,qat`: `network` is the converted actor, the same code as on the FPGA, and must equal `qat`.
5. `ccml deploy`, Coyote's build, `cc_benchmark -c 18` (see [workflow.md](workflow.md)).

Why not quantized from the start: one PPO step moves a weight by about `lr` × gradient (≈ 1e-3), less than an
8-bit weight step (≈ 0.008). Brevitas keeps float shadow weights, so updates accumulate, but the acting policy
only changes when a weight crosses a step: it jumps instead of moving smoothly, which works against PPO's small
trust-region steps, and straight-through gradients add noise. Float PPO does the bulk of learning; the
fine-tuning starts from a policy that already acts like it (distillation) and only has to repair what
quantization changed, with small steps.

`--init bc` refuses an `out/<module>/train/model.pt` that came from `rl-export` or `rl-qat` (its `metrics.json`
has a `source`): rerun `ccml train` for a behaviour-cloned start.

## Warm start from behaviour cloning

`ccml train rl_general` imitates DCQCN (`train.toml`, the shared `general_v1` dataset) with the same actor;
`ccml rl --init bc` copies its weights into the float policy (same layer sizes required). Use
`--set ppo.critic_warmup_rounds=3` with it. Whether it helps is an experiment: DCQCN with Coyote's parameters
recovers slowly (see the eval plots), so the cloned policy starts conservative.

## Multi-flow training

The scenarios are multi-flow training: every QP is an agent with the shared policy, rewarded for its own flow.
The single links can have several senders too (`--set env.senders=4 --set "env.start_gap_us=[0.0, 500.0]"`;
with `reward.kind = capacity`, `reward.fairness` adds a penalty for deviating from the fair share 1/n).
Training on the scenarios is a departure from Aurora, which trained single-flow only and checked fairness
afterwards: Coyote's deployment (incast tests on the HACC switch, several QPs) is multi-flow, and the supervised
models were trained on the same scenarios. `--set env.scenario_share=0` trains on single links only, as before.

## First results (local, short runs)

These runs predate the scenario mixture: single links only (20–100G, no capacity changes), `reward.kind =
capacity`, 8192 steps per round; their `config.json` records that. The case "10G, 2 µs (outside)" is now
`10G_2us` (inside the widened range).

| Run | Setup | Outcome |
|---|---|---|
| `local150` | scratch, latency 0.18, stopped after 60 rounds | Mean action at the upper clamp (+0.25): line rate, queue capped by PFC (~80 KB). Reward ~0.78 per decision vs ~0.95 for `ml_general` |
| `lat1_bc` | `--init bc` (1-epoch clone), latency 1.0, critic warm-up 3, 80 rounds | Holds the rate near capacity; σ 0.22 → 0.11, explained variance 0.97 |

`ccml rl-eval` of `lat1_bc` (firmware = the distilled, converted actor, run in closed loop):

| Case | DCQCN util / qdelay | `ml_general` | `rl_general` firmware | float policy |
|---|---|---|---|---|
| 40G, 2 µs | 0.69 / 0.86 µs | 0.97 / 1.45 µs | 0.96 / 0.45 µs | 0.96 / 0.40 µs |
| 100G, 1 µs | 0.99 / 0 | 0.99 / 0 | 0.99 / 0 | 0.99 / 0 |
| 25G, 4 µs, start at 0.3× | 0.33 / 0 | 0.74 / 2.07 µs | 0.89 / 0.78 µs | 0.88 / 0.68 µs |
| 10G, 2 µs (outside) | 0.88 / 9.2 µs | 0.63 / 0.20 µs | **0.00** | **0.00** |
| 50G, 10 µs (outside) | 0.10 / 0 | 0.27 / 0 | 0.91 / 2.29 µs | 0.90 / 2.28 µs |
| 100 → 25 → 100G | 0.49 / 2.10 µs | 0.53 / 0.48 µs | 0.83 / 0.37 µs | 0.82 / 0.38 µs |
| 4 flows, 100G (Jain) | 0.86 (0.73) | 0.94 (0.67) | 0.93 (1.00) | 0.94 (0.99) |

- The firmware matches the float policy within about 1 %: distillation (mean error 0.003 in log2) and
  quantization lose little.
- **10G collapses** (rate driven to the floor): 10G is below the training range (20–100G), where a decision
  interval carries few ACKs. `env.bottleneck_gbps` is now [5, 100]; a new run has to show it is fixed.
- Fairness in the incast case is good without multi-flow training, as in Aurora.
- These are short laptop runs (80 rounds, 0.65M decisions); the cluster run (500 rounds or more, several seeds)
  and a scratch start at latency 1.0 are still to do.

Quantization-aware fine-tuning of `lat1_bc` (`ccml rl-qat`, 30 rounds; firmware = the fine-tuned actor, converted):

| Case | float policy | fine-tuned actor (ns-3) | firmware |
|---|---|---|---|
| 40G, 2 µs | 0.96 / 0.40 µs | 0.97 / 0.35 µs | 0.97 / 0.35 µs |
| 25G, 4 µs, start at 0.3× | 0.88 / 0.68 µs | 0.90 / 0.60 µs | 0.90 / 0.60 µs |
| 10G, 2 µs (outside) | 0.00 | 0.00 | 0.00 |
| 50G, 10 µs (outside) | 0.90 / 2.28 µs | 0.92 / 1.88 µs | 0.92 / 1.88 µs |
| 100 → 25 → 100G | 0.82 / 0.38 µs | 0.78 / 0.40 µs | 0.78 / 0.40 µs |
| 4 flows, 100G (Jain) | 0.94 (0.99) | 0.94 (0.99) | 0.94 (0.99) |

- The firmware and the fine-tuned actor are identical in every case: the fine-tuning trains exactly what the FPGA
  runs.
- 30 rounds change little (better on four cases, worse on the capacity drop, which also varied between 0.65 and
  0.83 over the fine-tuning's evaluations): too short to judge, and the distilled actor was already close.

## Costs

Measured on a laptop (8 cores, 4 parallel simulations): an episode of 400 decisions at 20–100G takes 0.2–1 s of
CPU; a round of 8192 decisions about 5 s including the update. 500 rounds (4M decisions, Aurora's scale) are
under an hour; on 80 cores with `--jobs 80` the update, not ns-3, becomes the limit.

## Status

| Part | Status |
|---|---|
| ns-3 mode 12, decision log, `rdma_rl_link`, `ccml sim` for all modules | Works; `ml_general` closed loop vs DCQCN checked |
| Policy in ns-3 vs PyTorch | Same means (max difference 2e-9) |
| PPO loop | Works on the toy model and in ns-3 (short runs) |
| Long training | Short local runs only (above); cluster runs, seeds to do |
| Scenario mixture, utility reward, held-out evaluation | Implemented and tested end to end (10 rounds from scratch: rollouts, update, evaluation of cases and held-out scenarios); not trained yet. Next: a full behaviour-cloning run, then `ccml rl` with `--init bc` on the cluster |
| Distillation → firmware → closed loop | Works: `lat1_bc` exported, converted (bit-exact), firmware in closed loop ≈ float policy |
| Quantization-aware fine-tuning (`rl-qat`) | Works: ns-3 runs the quantized actor exactly (= Brevitas = firmware); 30-round test on `lat1_bc` |
| Multi-flow training | Through the scenarios (default) and `env.senders`; not trained yet |

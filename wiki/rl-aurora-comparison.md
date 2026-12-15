# rl_general and Aurora: where we follow it and where we diverge

`rl_general` orients itself at **Aurora** (Jay et al., "A Deep Reinforcement Learning Perspective on Internet
Congestion Control", ICML 2019; code: [PCC-RL](https://github.com/PCCproject/PCC-RL), `src/gym/network_sim.py`,
`src/gym/stable_solve.py`, `src/common/sender_obs.py`), because it showed that a small PPO-trained policy can do
congestion control. It is not a reimplementation. This page records the differences, why we chose them, and the
alternatives to try later.

## Aurora in short

| | Aurora |
|---|---|
| Decision step | Monitor interval (MI) = 0.5 × mean RTT of the previous MI (first MI: 3 × link latency); the new rate holds for the next MI |
| Observation | Last **10 MIs × 3 statistics** (30 values): latency gradient, latency ratio, send ratio |
| Action | a, unbounded; rate × (1 + 0.025·a) for a ≥ 0, rate / (1 − 0.025·a) for a < 0 |
| Reward per MI | 0.001 × (10 · throughput [packets/s] − 1000 · mean RTT [s] − 2000 · loss fraction) |
| Network | Actor and critic separate, each 32 → 16, tanh; Gaussian policy |
| Training | PPO (stable-baselines PPO1), γ 0.99, 8,192 steps per batch, minibatch 2,048, ≈ 3.9 M steps (≈ 10,000 episodes of 400 MIs), from scratch |
| Environment | One sender, one link; per episode random bandwidth 100–500 packets/s, latency 50–500 ms, queue 2–2,981 packets (log-uniform), random loss 0–5 %, initial rate 0.3–1.5 × bandwidth |

Paper findings worth remembering: a history of 2 MIs was about as good as 10, a single MI clearly worse; γ = 0.99
learned much faster than 0.5 (0 did not learn); linear models were much worse than a small network; fairness
between competing flows is an open problem (Aurora was trained with a single flow).

## Features: Aurora vs. `general_v1`

`rl_general` starts with the existing feature set **`general_v1`** (option A below): 8 features, already
implemented in C++ (`include/cc_ml/features/general_v1.hpp`) and shared with `ml_general`, with a dataset for
behaviour cloning.

| Aurora statistic | Meaning | In `general_v1` |
|---|---|---|
| Latency ratio: MI mean RTT ÷ smallest MI mean RTT of the connection | queue relative to the empty path | **Yes**: `q_fast`, `q_slow` = log2(RTT EWMA ÷ base RTT), two smoothings |
| Latency gradient: (mean RTT of the MI's second half − first half) ÷ MI length | is the queue growing or shrinking right now | **Partly**: `rtt_trend` = log2(fast ÷ slow RTT EWMA), smoothed, reacts later |
| Send ratio: sending rate ÷ acknowledged rate | does the sender exceed what the path delivers, and by how much | **No** |
| History of 10 MIs | trends, changes | **Partly**: fast and slow EWMAs (two time scales) instead of an explicit history |

`general_v1` has in addition: three ECN features (`ecn_fast`, `ecn_alpha`, `t_since_ecn`; the switch's ECN marks
are the main congestion signal in a datacenter, Aurora had none), the own rate, and the time since the previous
inference point.

### What is missing and what to try

- **Delivery rate (send ratio): the one real gap.** All our features say *that* the path is overloaded, none says
  *how much capacity there is*. With delivered rate = rate ÷ send ratio, a policy can set its rate to what gets
  through (as BBR does); without it, it can only probe up and back off (as DCQCN does). It is cheap: the ACKed
  packets are in `ccEvent.n_acked`, the own rate is known, so "acked ÷ sent" per interval needs no Coyote change.
  Caveat: "sent" estimated as rate × interval is too high when the QP has nothing to send or hits `rdma_flow`'s
  64-packet window, which then looks like congestion. Exact alternative: a per-QP counter of sent bytes in the
  Coyote stack, delivered to the module.
- **Latency gradient: helpful, not required.** In a lossless network it carries much the same information as
  send ratio > 1; its advantage over `rtt_trend` is speed (one interval instead of several EWMA time constants).
- **History: probably not needed.** Aurora's own result (2 MIs ≈ 10) and our two EWMA time scales suggest so. If
  something is missing, append the previous interval's 8 features (16 inputs) rather than a 10-step history.

Experiments, in order (each a new feature set, e.g. `general_v2`, never a change to `general_v1`, which
`ml_general` uses):

| Option | Features | Status |
|---|---|---|
| **A** | `general_v1` (8) | **current** |
| B | `general_v1` + delivery ratio (9) | first experiment after A |
| C | B + latency gradient, or + the previous interval's values | only if B is not enough |

## Decision interval: fixed vs. half an RTT

`rl_general` keeps `general_v1`'s **fixed interval: 4096 cycles = 16.4 µs per QP** (an inference point is the
first event after the interval has elapsed).

Aurora's alternative: **MI = 0.5 × mean RTT of the previous MI** (updated only when the MI had RTT samples; first
MI 3 × link latency, i.e. 1.5 RTT).

| | Fixed 16.4 µs (current) | Half an RTT (Aurora) |
|---|---|---|
| Reaction time | independent of the RTT: at 2 µs RTT one decision per ~8 RTTs (slow), at 40 µs about 2.4 per RTT (fast) | always 2 decisions per RTT, at every RTT |
| Statistics per decision | many ACKs, stable values | few ACKs at short RTTs (at 2 µs RTT and 4 KB packets: about 3), noisy |
| RTT invariance | the time scale of the policy depends on the RTT, so it must learn per RTT range | the decision step is in RTT units, so the same policy fits all RTTs better |
| Discount factor | γ refers to 16.4 µs | γ refers to half an RTT, a consistent horizon in RTTs |
| Hardware | one inference per QP every 4096 cycles: low, predictable load | per-QP timer comparing elapsed cycles with a stored RTT (cheap), but inferences per second grow as the RTT shrinks and with the number of QPs; needs a minimum (e.g. 1 µs = 250 cycles) |
| Dataset (behaviour cloning) | exists | inference points and labels would have to be recomputed |

To try it: a feature set variant whose `update()` signals an inference point after max(MI_MIN, ½ mean RTT)
instead of `INFER_INTERVAL`. The rest of the module stays the same. Worth trying together with option B, and
especially if the policy reacts too slowly at short link delays.

## Other differences

| | Aurora | `rl_general` | Why |
|---|---|---|---|
| Action | a with α = 0.025 (±2.5 % per MI for a = ±1) | y = log2(rate factor), clamped to [-1, 0.25] (module contract, as `ml_general`) | same rate integrator as all modules; the clamp limits the step instead of α |
| Reward | raw units (packets/s, s) | normalized: throughput ÷ capacity, RTT ÷ base RTT (weights in `rl.toml`) | at 100 Gbit/s and µs RTTs Aurora's raw weights make the latency term vanish |
| Network | 32 → 16, tanh, float | 8 → 32 → 16 → 1, ReLU, float in training, then quantized | hls4ml implements tanh as a lookup table, which breaks the bit-exact check against PyTorch; ReLU keeps it |
| Environment | Python packet simulator, one sender, random loss up to 5 % | ns-3 with the module's C++ in the loop, one flow first, PFC on (lossless) | same code as on the FPGA; RoCE runs lossless; random loss would cripple go-back-N |
| Start | from scratch | from scratch and from the behaviour-cloned actor, compared | the dataset for `general_v1` exists |

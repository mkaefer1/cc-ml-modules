# Model design: RTT invariance, windows, live inference

How an ML congestion-control model for the Coyote RoCE stack should be structured so that it

1. does not depend on a fixed or predetermined base RTT,
2. uses statistics over recent packets (windows) as inputs, and
3. can be trained on samples although it runs live, on a stream of `ccEvent`s, with its own outputs
   feeding back into its inputs.

The three questions have a common answer. Split the model into **a stateful preprocessing stage per
QP** and **a stateless network**. The history lives in the state, the network sees a fixed-size
snapshot of it, and each snapshot is one training sample.

```
ccEvent ──► per-QP state (BRAM)                         ──► features ──► MLP ──► action ──► rate integrator ──► ccExtRateUpd
            min-RTT tracker, EWMAs, counters, last rate      (normalized,          (Δ, not             (state,
            updated on EVERY event                            snapshot)            absolute rate)       outside the MLP)
                         ▲                                                                              │
                         └──────────────────────── current rate (feedback loop) ────────────────────────┘
```

## 1. An RTT-agnostic model

There are four ways to get there. They combine well.

### a) Normalize by an online base-RTT estimate (preprocessing, deterministic)

The feature stage tracks `min_rtt` per QP: the two-window minimum planned in Coyote's
`custom-wiki/cc-architecture-plan.md`, section 6.6. The model only sees ratios such as `rtt / min_rtt`
or `(rtt − min_rtt) / min_rtt` (queueing delay relative to base), never absolute ns. TIMELY, Swift and
BBR all do this.

- Advantages: robust, explainable, cheap, and bit-exact between Python and hardware.
- Known weakness: with a permanent standing queue the minimum never reaches the true base. The window
  reset limits that, and training on scenarios with standing queues teaches the model to cope.

### b) Scale-free features

Pick features that don't change when every RTT is multiplied by a constant:

- the normalized gradient `(rtt_t − rtt_{t−1}) / min_rtt` (TIMELY's main signal);
- the short-term trend relative to the long-term trend, e.g. `ewma_fast / ewma_slow`;
- log domain: `log2(rtt) − log2(min_rtt)` turns ratios into differences. In hardware, log2 is roughly a
  leading-zero count plus a few bits, which is cheap and gives a large dynamic range at low bit width.

### c) Domain randomization during training

Randomize the base RTT in ns-3 across a wide range: link delays, number of hops, an added processing
delay per host. The model then **can't** rely on a fixed value and has to learn the invariance.
Without this, even normalized features contain hidden assumptions, e.g. how often ACKs arrive relative
to the RTT. This is probably the most effective single measure.

### d) A learned estimate as a second output ("loopback")

In simulation you know ground truth that hardware never sees: the actual base RTT and queue length.
Give the model an **auxiliary head** that predicts the current queueing delay, trained as a supervised
target from the ns-3 queue logs alongside the rate. This forces the network to learn an internal
representation of "how congested is the path".

The head can be used as an extra output only, or its output can be fed back as a feature at the next
step. **Be careful with the feedback:** a learned estimate fed back into itself can drift, because
nothing anchors it. If something is fed back, make it the deterministic min filter (a), not a learned
value.

### Recommendation

(a) + (b) as features, (c) in data generation, and (d) optionally as an auxiliary output for better
training. Don't feed a learned value back.

## 2. Windows in preprocessing, with EWMAs

Computing window statistics in a feature stage and passing them to the model as inputs is the right
approach. Every hardware ML system does this, because hls4ml models have a fixed input size and no
memory.

### Sliding window (box) vs. EWMA

- A window of N samples (as in Jolanda's model) has to **store** the last N values per QP and
  statistic, because the oldest one gets subtracted: N × bits × QPs of BRAM. With N = 8, three
  statistics and 500 QPs this is already noticeable.
- An **EWMA with a power-of-two gain**, `x += (sample − x) >> k`, needs **one register** per statistic
  and QP, plus a shift and an add. It is the standard in CC (DCQCN's α, TCP's srtt). k = 3 roughly
  corresponds to a window of 8.
- **Multiple time scales are cheap with EWMAs.** `rtt_ewma_fast` (k=2) and `rtt_ewma_slow` (k=5) cost
  two registers, and their ratio is a trend feature that is also scale-free.

### Window in packets or in time?

ACK-based windows (the last 8 ACKs) span very different amounts of time depending on rate: at 1% of
line rate, 8 ACKs take 100× longer than at line rate. That is often what you want (the signal is
ACK-clocked, like TCP), but then the model should also see the rate or the ACK spacing so it can
interpret the window. Alternatively, update EWMAs per event but scale the gain by the elapsed time
(`ts` difference). That is more expensive.

### Raw samples instead of statistics?

The model could get the last N raw values (RTT, ECN, Δt) and learn the statistics itself. That is more
flexible but needs N×3 inputs and more area, and storage per QP again. Precomputed statistics are
cheaper and work well with small MLPs. Start there.

### One implementation, bit-exact

The feature stage has state and fixed-point arithmetic (EWMA shifts round). If Python computes it in
float and the hardware in `ap_fixed`, they diverge. Write the feature stage **once in C++ with
`ap_fixed`** and use the same code in HLS and in dataset creation (from Python via pybind11, or a small
C++ tool that processes the ns-3 logs). Python only trains.

## 3. Samples vs. live inference

### Why the sample approach still works

Supervised learning needs each sample's input to contain everything relevant for the decision (the
Markov idea): if the state at time t summarizes enough of the history, the decision depends only on
the state. The feature stage produces exactly that summary (EWMAs, min RTT, counters). One sample is:

> (feature snapshot after event t, the expert's decision after event t)

The samples are not independent of each other, but each one carries its history in its features, so
they can be shuffled for SGD. This is the standard way to train on time series with sliding windows.

### How the dataset is built

Replay each flow's ns-3 log **in order** through the feature stage (the same code as in hardware). At
every event where inference will happen in hardware, write one row (features plus label). This is
exactly the live process, run offline. Per-QP state is reset at `INIT`, as in hardware.

### When to run inference

- Update the state on **every** event (ACK, CNP, NAK, TIMEOUT).
- Run inference **on ACKs**: either on every ACK, or only every N ACKs or once per RTT. That reduces
  load and makes each decision cover a meaningful time span; DCQCN and Swift also work on a per-RTT or
  timer granularity.
- The rule must be **the same in training and hardware**: if hardware infers every 4th ACK, the
  dataset contains only every 4th ACK as a row.
- Before the window is warm (fewer than N ACKs since `INIT`): keep the line rate or a fixed start
  rule, and do the same in training.

### The real problem: the feedback loop

In training, the rate features come from the expert's (DCQCN's) trajectory. In live operation they
come from the model's own previous outputs. Small errors push the system into states that never
appeared in training, which causes larger errors: **covariate shift** (in imitation learning,
"compounding errors"). Countermeasures, from simple to complex:

1. **Output an action instead of an absolute rate.** The model predicts a factor,
   `rate_new = rate × f` (f encoded in log2 steps), or an increment. The rate integrator lives outside
   the model as plain state. The model then needs neither the absolute rate nor the line rate as input
   (another invariance), and the feedback becomes a simple, controllable integrator. `rate / line_rate`
   is still useful as a feature, to know how much room there is.
2. **Noise injection:** during training, perturb the rate features (and in general the inputs that
   depend on the model's past actions). The model learns to recover from states slightly off the
   expert's trajectory.
3. **DAgger:** run the trained model in ns-3 in closed loop and log the states it reaches. Have DCQCN
   compute in parallel, as a shadow without control, what it would do in those states. Add these
   states plus the expert decisions to the dataset and retrain, 2–4 rounds. This directly targets the
   distribution shift. In ns-3 this is easy because the C++ model and the feature stage run there anyway.
4. **Reinforcement learning (e.g. PPO) with ns-3 in the loop:** training happens on the model's own
   closed-loop trajectories, so there is no distribution shift by construction. A reward (throughput,
   queueing delay, fairness) replaces imitating an expert, which also allows **beating** DCQCN. Costly
   in compute and setup. A common path is imitation as a warm start, then RL fine-tuning.
5. **Recurrent model (GRU/LSTM):** the network carries its own hidden state per QP instead of
   hand-built features, trained on sequences with BPTT. hls4ml supports GRU/LSTM, but the hidden state
   per QP has to live in BRAM, the circuit is much bigger, and training is harder. Keep this for later
   if the feature approach is not enough.

### Validation

Split the dataset by **scenario or flow**, never by random rows. Neighboring rows are almost
identical, so a random split leaks test data into training and the test error looks far too good. The
decisive test is closed loop in ns-3 (throughput, queues, fairness, FCT), not the MAE on a test set.

## Summary

- **Preprocessing:** per-QP state with min-RTT tracker, multi-timescale EWMAs and counters, updated on
  every event. One C++ `ap_fixed` implementation, identical for dataset generation and hardware.
- **Features:** relative and scale-free (ratios to min RTT, fast/slow trends, ECN rate, ACK spacing
  relative to the expected spacing, `rate / line_rate`).
- **Model:** a small MLP that outputs a multiplicative rate change. The integrator sits outside the
  model.
- **Data:** ns-3 with randomized base RTTs and diverse scenarios. Samples are created by replaying each
  flow in order through the feature stage, one row per inference point.
- **Training:** imitation of DCQCN with noise injection, then DAgger in ns-3, and optionally RL
  fine-tuning later.

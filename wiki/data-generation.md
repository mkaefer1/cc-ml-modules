# Training data generation in ns-3

How the imitation-learning data is produced: DCQCN (with the parameters of Coyote's DCQCN module) acts as the
expert in ns-3, over many variations of Jolanda's `rdma_cc` scenarios. This page covers the approach (why the
data looks the way it does) and the implementation (how to run it, what comes out).

```
sweeps/*.toml ──► ccml sweep (cc_ml/datagen/sweep.py) ──► ns-3 scenario binaries (parallel)
   scenarios × options        build, run, convert        rdma-scenario-common.h: options, Coyote DCQCN
                                    │
                                    ▼
                    out/ns3/<sweep>/<run id>/{packets, dcqcn_state, queue}.parquet, params.json, ...
                    out/ns3/<sweep>/manifest.csv
                                    │
                                    ▼
                    ccml dataset <module> (cc_ml/dataset/build.py): replay the events through the module's
                    feature set -> out/datasets/<feature set>/<sweep>/<run id>.parquet (features, label_raw)
```

## 1. Approach

### Scenarios as templates

The 11 scenarios in `ns3/simulator/ns-3.39/examples/rdma_cc/` cover different traffic patterns, all on one
switch with 100 Gbps links:

| Run name | File | Pattern |
|---|---|---|
| `rdma_one2one` | `rdma_simple_packet.cc` | one flow, no congestion (baseline) |
| `rdma_many_to_one` | `rdma_many_to_one.cc` | incast, 9 → 1 |
| `rdma_many2many` | `rdma_many_to_many.cc` | 6 senders → 4 receivers |
| `rdma_all_to_all` | `rdma_all_to_all.cc` | waves of all-to-all flows |
| `rdma_2rings` | `rdma_ring.cc` | ring communication |
| `rdma_elephant_mouse` | `rdma_elephant_mice.cc` | long flows plus waves of short flows |
| `rdma_synchronized_burst` | `rdma_synchronized_bursts.cc` | synchronized on/off bursts |
| `rdma_dynamic` | `rdma_dynamic.cc` | three load phases |
| `rdma_disappear` | `rdma_disappear.cc` | senders leave one by one (bandwidth reclamation) |
| `rdma_ml` | `rdma_ml.cc` | Jolanda's "chaos" scenario |
| `rdma_ml2` | `rdma_ml2.cc` | Jolanda's RTT trap scenario |

Run once each, they would give 11 runs that differ only in traffic pattern. A model that is meant to be
scenario and RTT agnostic needs data that varies exactly in those dimensions. So the scenarios are run many
times with different options:

| Dimension | Option | Why |
|---|---|---|
| Traffic pattern | the scenario | situations the model must handle |
| **Base RTT** | `--linkDelay` | the model must not learn one RTT (see [model-design.md](model-design.md)); base RTT ≈ 4 × link delay plus serialization |
| ECN marking | `--kmin`, `--kmax`, `--pmax` | different switch configurations, different congestion signal density |
| Randomness | `--run` (the seed) | ECN marking is random: the same setting with different seeds gives different runs, also used as held-out runs for validation |

**`--run` is the random seed of a simulation.** All randomness in a scenario (above all the ECN marking at the
switch) is drawn from ns-3's random number generator. `--run=N` selects its run number (ns-3's term:
`RngSeedManager::SetRun(N)` picks an independent random stream for the fixed global seed) and also seeds the C
library's `rand()` with `N`. The same options with the same `--run` reproduce a run exactly; a different `--run`
gives an independent repetition of the same setting.

Not varied (yet): number of senders and flow sizes. They are compile-time constants used for array sizes in
the scenarios; making them options needs per-scenario changes.

### One consistent expert: Coyote's DCQCN

Imitation learning needs one expert: the same situation must always get the same kind of decision. All
scenarios therefore use the same DCQCN parameters, those of Coyote's DCQCN module
(`hw/services/network/hls/ib_transport_protocol/cc/cc_modules/dcqcn.hpp` in Coyote), so the model imitates the
algorithm it will be compared against on the FPGA.

| Coyote DCQCN | Value | ns-3 attribute (mlx DCQCN) | Option |
|---|---|---|---|
| g (`G_SHIFT = 8`) | 1/256 | `EwmaGain` | `--ewmaGain` |
| K: alpha decay without CNP | 55 µs | `AlphaResumInterval` | `--alphaResume` |
| T: rate increase timer | 55 µs | `RPTimer` | `--rpTimer` |
| N: min time between two cuts | 25 µs | `RateDecreaseInterval` | `--rateDecInterval` |
| F: fast recovery steps | 5 | `FastRecoveryTimes` | `--fastRecovery` |
| R_AI | 40 Mb/s | `RateAI` | `--rateAI` |
| no byte counter, no hyper increase | – | `RateHAI` = R_AI (hyper increase becomes additive increase) | `--rateHAI` |
| rate floor | 10 Mb/s | `MinRate` | `--minRate` |
| rt = rc on every cut | – | `ClampTargetRate = true` | `--clampTargetRate` |

Remaining differences between the two implementations (ns-3's model is not changed):

- **Cut timing:** Coyote cuts as soon as a CNP arrives (at most once per N). ns-3 checks every N whether a CNP
  arrived and cuts then, so a cut comes up to 25 µs later.
- **Alpha update:** Coyote raises alpha on every CNP and decays it after K without one. ns-3 updates alpha
  once per K: up if a CNP arrived in that window, down otherwise.
- **Congestion notification:** Coyote's receiver sends CNP packets, paced to one per 50 µs per QP. In ns-3
  the receiver sets a CNP flag on the ACK of every CE-marked packet; the reaction point batches them per N
  and K anyway. This matches Coyote's ECN echo on ACKs (`EN_ACK_ECN`), which the features use.

The DCQCN options exist so that the expert can be changed for a whole sweep (e.g. Jolanda's original values:
g = 1/16, K = 55, T = 20, N = 4, R_HAI = 100 Mb/s, MinRate = 100 Mb/s, no clamping), not to vary it within one
dataset.

### Splits and balance

- **Split by run and scenario, never by row.** Neighboring rows of a flow are almost identical; a random row
  split leaks test data into training.
  - Validation: held-out seeds (`--run`) of the training settings.
  - Generalization: held-out scenarios, ideally leave-one-scenario-out. `rdma_ml` and `rdma_ml2` (designed to
    break CC algorithms) are good test-only candidates.
  - RTT generalization: hold out a link delay, e.g. train on 0.5–5 µs and test on 10 µs.
- **Balance:** scenarios produce very different amounts of data (from 24 k to almost 1 M ACKs per run) and most
  ACKs see no congestion (ECN share 0–2 %). Cap or weight samples per scenario and keep enough congested
  phases.

### Decisions: label, inference points, action

Supervised learning needs pairs of *input* (what the sender knows at a moment) and *label* (what the expert did
in that situation). Three choices define them; they hold for the dataset, ns-3 and the hardware alike.

**What DCQCN does (measured, base sweep, 2 µs links, ECN 50/250 KB, seed 1, all scenarios; 4.6 M ACKs,
175,537 rate changes):**

| Finding | Number |
|---|---|
| ACKs followed by a rate change | 3.8 % |
| ACKs between two changes | median 16 (5–95 %: 3–48) |
| Time between two changes | median 55 µs (5–95 %: 45–59 µs) = DCQCN's timer T |
| Increases / cuts | 95 % / 5 % |
| Increase | median +0.4 % (5–95 %: +0.1 % to +2.5 %) |
| Cut | median ×0.94; ×0.5 at the first cut of a flow (alpha = 1) |

DCQCN is clock driven: every 55 µs a small step up, now and then a cut. When the next step comes depends on its
timer phase, how deep a cut is on its alpha; neither is visible in the ACK stream.

1. **Label: the expert's rate change over the next interval.**
   `label = log2(expert rate at the next inference point / expert rate now)`, clipped to [-1, 0.25].
   - Rejected: "rate of the next `DATA_TX` after each ACK" (Jolanda's label). 96 % of those labels are "no
     change", the rest depend on the invisible timer phase; the model learns to keep the rate.
   - Rejected: "the next rate change event": needs its timing, i.e. the hidden timer again.
   - The interval label describes what DCQCN did over a span of time, wherever its timer was, and matches the
     module's job: set the rate for the coming interval.
2. **Inference points: the first ACK at least 4096 cycles (16.4 µs) after the previous one** (or after INIT,
   once an RTT sample exists).
   - A power of two: one comparison of the event timestamp, no division.
   - About three decisions per DCQCN period, so a reaction to congestion within ~16 µs plus the ACK spacing.
   - At most one model run per 16 µs per QP instead of one per ACK (every 84 cycles at line rate): room for
     the II ≤ 9 requirement and a high ReuseFactor; about 10× fewer, less correlated dataset rows.
   - Absolute time, like DCQCN's own timers, so labels are consistent across link delays.
   - At very low rates ACKs, and therefore decisions, are rare. The time since the previous inference point is
     an input feature, so the model can make larger steps after longer gaps; the label is measured over the
     actual interval.
3. **Action: `y = log2(new rate / current rate)`**, `ap_fixed<12,2>` (10 fraction bits, smallest step +0.07 %),
   applied by the module's rate integrator as `rate *= 2^y`, y clamped to [-1, 0.25], the rate to
   [10 Mb/s, line rate].
   - Independent of the link speed (Jolanda: absolute rate in bit/s, tied to 100 Gb/s).
   - Small steps stay visible: DCQCN's increases are as small as +0.1 % (log2 ≈ 0.0015).
   - Regression rather than classes: the cut depth depends on alpha, which fixed classes cannot express.

Consequence for the features: DCQCN's hidden state can only be estimated from history, so the features include a
slow, alpha-like ECN average, the time since the last ECN echo and since the last inference point, and the rate
relative to line rate (see the feature table in section 2).

## 2. Implementation

### ns-3 changes (in `ns3/simulator/ns-3.39`)

ns-3 is part of this repository and versioned with it: the scenarios, the RDMA model changes and the sweep
files belong to the data a model was trained on, so one commit captures simulator, data generation, features
and model together. It started as a copy of Jolanda's `ns3_rdma` (`simulator/ns-3.39`); build outputs
(`build/`, `cmake-cache/`) and simulation outputs are git-ignored.

- **Mode 11 and libtorch removed** from `src/point-to-point` (Jolanda's ML model; not compatible with this
  architecture). Scenarios that used it run DCQCN.
- **DCQCN state logs fixed:** five scenarios looked up QPs with ports that did not match their flows and logged
  nothing or only some senders. `many_to_one` was fixed directly; the other four now log every active QP, with
  an extra `flow_num` column.
- **`examples/rdma_cc/rdma-scenario-common.h` (new)**, included by every scenario:
  - the DCQCN parameters above as defaults (the scenarios' own DCQCN constants were removed);
  - `ParseScenarioArgs()`: the command-line options (below); seeds the random number generators from `--run`;
  - `ScenarioBaseDir()`: output folder (`--outDir` or the old default `data_out/<scenario>/<cc>`), writes
    `params.json` with every option of the run.
- **Per scenario:** options parsed first in `main()`, link delay from `--linkDelay`, ECN thresholds and stop
  time overridable (the scenario's values stay the defaults), pcaps only with `--pcap=true`.

Options of every scenario:

| Option | Default | Meaning |
|---|---|---|
| `--outDir` | `data_out/<scenario>/<cc>` | output folder |
| `--run` | 1 | random seed: ns-3 run number (`RngSeedManager::SetRun`) and `srand()` |
| `--linkDelay` | `1us` | propagation delay of every link |
| `--kmin`, `--kmax`, `--pmax` | scenario's values (50/250 KB, 0.5; `rdma_ml2`: 80/320) | ECN marking |
| `--simStop` | scenario's value | simulation end (s) |
| `--pcap` | `false` | packet captures (several 100 MB per run) |
| `--ewmaGain`, `--alphaResume`, `--rpTimer`, `--rateDecInterval`, `--fastRecovery`, `--rateAI`, `--rateHAI`, `--minRate`, `--clampTargetRate` | Coyote DCQCN | the expert |

A single run by hand, from the repository root:

```
uv run python ns3/simulator/ns-3.39/ns3 run "rdma_many_to_one --outDir=/tmp/m2o --linkDelay=2us --run=3"
```

Run ns-3's `ns3` wrapper from the repository root with `uv run python`, so it uses this project's Python 3.11:
ns-3.39's wrapper does not work with Python 3.14+, and inside `ns3/simulator/ns-3.39` uv would pick up ns-3's
own `pyproject.toml` (its Python bindings packaging) and create a separate environment there.
`ns3/simulator/ns-3.39/configure.sh` configures the build the same way.

### Sweep runner: `ccml sweep` (`cc_ml/datagen/sweep.py`)

```
uv run ccml sweep sweeps/dcqcn_base.toml                 # whole sweep
uv run ccml sweep sweeps/dcqcn_base.toml --dry-run       # list the runs
uv run ccml sweep sweeps/dcqcn_base.toml --filter many_to_one --limit 3
```

1. Reads a **sweep file** (`sweeps/*.toml`): name, ns-3 folder, output folder, parallelism, options for
   every run (`[fixed]`) and the lists to combine (`[matrix]`). Every combination is one run; a list of
   tables (like `ecn`) sets several options together.
2. Builds the scenarios once (`./ns3 build`), then runs the binaries directly, one per CPU core.
3. Converts each run's CSV logs to Parquet, deletes the CSVs, and writes `summary.json`.
4. Skips runs whose `summary.json` says `ok`, so an interrupted sweep continues (`--force` reruns).
5. Writes `manifest.csv` with one line per run.

`sweeps/dcqcn_base.toml`: 11 scenarios × link delay {0.5, 1, 2, 5, 10 µs} × ECN {50/250 KB, p 0.5;
100/400 KB, p 0.2} × runs {1, 2, 3} = **330 runs**.

First complete run of this sweep (8 cores): all 330 runs ok, about 5 minutes (2,325 s of simulation in
total), 5.8 GB, 139 million ACK rows.

| Link delay | Median min RTT | Mean ECN share of ACKs |
|---|---|---|
| 0.5 µs | 2.1 µs | 0.35 % |
| 1 µs | 4.1 µs | 0.57 % |
| 2 µs | 8.1 µs | 0.89 % |
| 5 µs | 20.1 µs | 1.50 % |
| 10 µs | 40.1 µs | 2.37 % |

Per scenario, the ECN share ranges from 0 (`rdma_one2one`) over 0.5–0.8 % (most) to 3.3–3.5 %
(`rdma_synchronized_burst`, `rdma_ml2`). Different seeds (`--run`) give different results in every scenario
except `rdma_one2one`, which has no ECN marking and is therefore deterministic.

### Output

```
out/ns3/<sweep>/
  manifest.csv          run_id, options, status, wall_s, data_tx, acks, ecn_share, flows, min_rtt_ns, max_queue_bytes
  <run id>/             e.g. rdma_many_to_one__linkDelay-2us__kmin-50__kmax-250__pmax-0.5__run-1
    params.json         every option of the run, including the DCQCN parameters
    packets.parquet     training data (below)
    dcqcn_state.parquet DCQCN state every 5 µs per QP
    queue.parquet       switch queue occupancy per port every 500 ns
    fct.txt             flow completion times
    sim.log, summary.json
```

`packets.parquet`, one row per event:

| Column | Meaning |
|---|---|
| `time_ns` | simulation time |
| `sender_id`, `receiver_id`, `flow_num` | flow (`flow_num` is unique per flow, also in `dcqcn_state` where present) |
| `event` | `DATA_TX` (sender sends a packet), `ACK`/`NACK` (sender receives one); receiver-side rows have other fields 0 |
| `ecn` | on ACKs: CNP flag = ECN echo of a CE-marked packet |
| `curr_rtt` | on ACKs: RTT of the acknowledged packet (ns) |
| `ack_delta`, `tx_delta` | time since the previous ACK / data packet of the flow (ns) |
| `rate_bps` | the flow's current DCQCN rate |
| `pkt_size`, `alpha`, `flow_size` | packet size, DCQCN alpha, flow size in bytes |

`dcqcn_state.parquet`: `sender_id`, `receiver_id`, `time_ns`, `rate_bps`, `target_rate_bps`, `alpha`,
`rp_stage` (plus `flow_num` in `many2many`, `all_to_all`, `elephant_mouse`, `synchronized_burst`;
`one2one` has no sender/receiver columns).

### Data hygiene

- `curr_rtt` of an ACK whose sequence number the sender did not record is the absolute simulation time:
  filter implausible values (e.g. above 100 × the run's minimum RTT).
- The first ACKs of a flow see no history; the dataset builder handles the warm-up like the hardware does.
- Check `manifest.csv` before use: status, ECN share (no marks means nothing to learn about congestion).

### Dataset: `ccml dataset` (`cc_ml/dataset/build.py`)

```
uv run ccml dataset ml_general out/ns3/dcqcn_base
```

The dataset belongs to a **feature set**, not to a module: the module argument only selects the feature set
(`module.toml`), and every module with that feature set (e.g. `ml_general` and `rl_general`, both `general_v1`)
trains on the same files. Each module clips `label_raw` to its own action range when it trains.

1. Compiles `include/cc_ml/replay_main.hpp` for the feature set with g++ (environment from
   `cc_ml/coyote/hls_env.py`) into `out/datasets/<feature set>/.build/replay`. The replay includes
   `include/cc_ml/features/<feature set>.hpp`, the same code as on the FPGA and in ns-3, and reports the feature
   names itself (`replay --info`).
2. Per run (in parallel): the sender-side rows (`DATA_TX`, `ACK`, `NACK`) in time order go to the replay. Per
   flow it calls INIT at the flow's first row, turns every ACK/NACK into a `ccEvent` (times and RTT in 4 ns
   cycles, `ece` from the ECN echo, `rtt_valid` false for ns-3's garbage RTTs) and, at every inference point,
   writes the feature vector together with the expert's current rate (teacher forcing: the rate input is
   DCQCN's rate, not one the model chose).
3. The label of a point is computed from the expert's rate at the next point of the same flow; the last point
   of a flow has none and is dropped.

Output, `out/datasets/general_v1/<sweep>/`:
- `<run id>.parquet`: one row per inference point with `run_id`, `scenario`, `linkDelay`, `kmin`, `kmax`,
  `pmax`, `run` (seed), `flow_num`, `time_ns`, `rate_bps`, the 8 features (float, exact values of the
  `ap_fixed<16,1>` inputs), `dt_next_ns` (interval length), `label_raw`, and simulation metadata for
  losses and rewards only (`seniority`, `rtt_ratio`, `ecn_curr`, `ecn_sum8`, see [training.md](training.md));
- `manifest.csv`: per run rows, flows and label statistics;
- `dataset.json`: feature set, feature names, label definition, inference interval.

Datasets built before the restructure also have a `label` column (clipped to [-1, 0.25]); training ignores it.

Features of the feature set `general_v1` (`include/cc_ml/features/general_v1.hpp`), all scale free and in [-1, 1) as `ap_fixed<16,1>`:

| # | Name | Definition |
|---|---|---|
| 0 | `q_fast` | log2(fast RTT EWMA / base RTT) / 8 (EWMA gain 1/4 per RTT sample) |
| 1 | `q_slow` | log2(slow RTT EWMA / base RTT) / 8 (gain 1/32) |
| 2 | `rtt_trend` | log2(fast / slow RTT EWMA) / 2 |
| 3 | `ecn_fast` | per-ACK EWMA of the ECN echo (gain 1/8) |
| 4 | `ecn_alpha` | per-interval EWMA of "ECN echo or CNP in this interval" (gain 1/64): DCQCN-alpha-like |
| 5 | `t_since_ecn` | log2(cycles since the last ECN echo or CNP) / 32; ~1 if none yet |
| 6 | `t_since_infer` | log2(cycles since the previous inference point) / 32 |
| 7 | `rate` | log2(current rate / line rate) / 16 |

Base RTT: two-window minimum of the RTT samples, window 2^23 cycles (33.6 ms). log2 is Mitchell's approximation
(leading one plus a linear mantissa, error below 0.09), integer only.

First check (one run per scenario, 2 µs links, ECN 50/250 KB, seed 1: 560,552 rows from 4.6 M ACKs):
- intervals 16.5–22.5 µs (5–95 %);
- labels: 29.7 % up, 68.8 % keep, 1.5 % down (three intervals per DCQCN period, one of them with its step);
  0.08 % clipped;
- labels follow the ECN features: mean label −0.216 shortly after an ECN echo (`t_since_ecn` < 0.4), +0.003
  otherwise.

Full base sweep (`dcqcn_base`, 330 runs): 16.2 M rows, 361 MB, all runs ok; labels 29.0 % up, 69.4 % keep,
1.7 % down, 20,328 clipped. Rows per scenario range from 14.6 k (`rdma_one2one`) to 3.65 M (`rdma_disappear`):
balance them when training.

### Next steps

- **Training:** the pipeline is in place (see [training.md](training.md)).
- **More variety:** senders and flow sizes as options; further sweep files.
- **DAgger:** the same sweep files with the trained model in ns-3 (closed loop), DCQCN as a shadow expert.

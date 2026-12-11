# Reading the training plots

`modules/ml_general/model/train.py` writes six plots to `out/ml_general/train/plots/` at the end of training
(`plots.py` redraws them from the last run). This page explains what each one shows, how to read it, what a good
result looks like and which patterns point to which problem. How the plots are produced is in
[training.md](training.md).

## Basics

- **y** is the model's output and the label: `log2(new rate / current rate)` over one inference interval
  (16.4 µs). 0 = keep the rate, −1 = halve it, +0.1 ≈ +7 %. See [data-generation.md](data-generation.md).
- **Expert** = DCQCN (with Coyote's parameters), whose decisions the model imitates.
- **Decision kinds** of the expert in an interval: **cut** (y < 0, about 1.5 % of the rows), **keep** (y = 0,
  about 69 %), **raise** (y > 0, about 29 %). DCQCN acts on a ~55 µs timer, so most 16 µs intervals contain no
  change.
- **Splits**: *train*; *validation* (trained scenarios and link delays, held-out seeds); *held-out scenarios*
  (traffic patterns never trained on); *held-out link delay* (a base RTT never trained on). Validation shows
  how well the model learned; the two held-out splits show how well it generalizes.
- **Teacher forcing**: every row starts from the expert's actual state and rate. All plots therefore evaluate
  single decisions, not the closed loop in which the model's own decisions shape what it sees next. That is
  what the ns-3 test is for.

## 1. `training_curves.png`: is training making progress?

Four panels, one value per epoch:

| Panel | Shows | Good |
|---|---|---|
| Training loss | the loss (`loss.py`) averaged over the epoch | falls and flattens out |
| Validation: mean absolute error of y | average deviation from the expert's y on the validation split | falls along with the loss |
| Validation: direction accuracy | share of rows where the model moves the rate in the expert's direction (down / keep / up) | high (see caveat) |
| Validation: cuts | **recall**: when the expert cut, the share where the model also cut; **precision**: when the model cut, the share where the expert had cut | both high |

A dotted line marks the start of the export fine-tune: the epochs after folding the input BatchNorm into the first
layer (see [training.md](training.md)). A small jump at that line is the folding; the fine-tune should recover it.

How to read it:
- **Training loss still falling at the last epoch**: not converged; more epochs or a higher learning rate may help.
- **Training loss falls, validation error rises**: overfitting.
- **Validation curves jump between epochs**: the model's outputs near 0 flip between "exactly 0" and "slightly
  non-zero", or the learning rate is too high. Compare the final values of several runs rather than single epochs.

**Caveat on direction accuracy and cut precision:** "keep" counts only if the model outputs **exactly 0**. A
regression rarely does; it outputs e.g. −0.001 (a 0.07 % reduction, practically "keep"). Then most "keep" rows
count as wrong (direction accuracy drops towards the share of "raise" rows, about 0.3), and every tiny negative
output counts as a cut (precision collapses). Low or jumpy values of these two metrics can therefore mean
"small bias around 0" rather than "wrong decisions"; check plots 2 and 6 before concluding.

## 2. `pred_vs_label.png`: how close is each single decision?

One density map per split (validation, held-out scenarios, held-out link delay): x = the expert's y, y = the
model's y, darker = more rows (log scale). **Perfect imitation lies on the dashed diagonal.**

| Pattern | Meaning |
|---|---|
| Dense spot at (0, 0) and a cloud just right of it | keeps and small raises reproduced: the common case |
| Vertical column at x = −1 spread from 0 to −1 | the expert halves the rate (first cut of a flow, α = 1); the model recognizes a cut but not its depth |
| Vertical column at x = 0 reaching down | the model cuts where the expert kept: false cuts, often a timing offset of one interval (see plot 6) |
| Horizontal band at y ≈ 0 for x < 0 | the expert cut, the model barely: missed or too shallow cuts |
| Points above the diagonal for x < 0 in general | cuts too shallow; below the diagonal: too deep |
| Held-out panels much more scattered than validation | the model does not transfer to unseen traffic patterns or base RTTs |

## 3. `errors_by_decision.png`: where does the error come from?

Mean absolute error of y, separated by what the expert did (cut, keep, raise), one bar per split.

- The error on **cuts** is usually far larger than on keeps and raises, while cuts are only about 1.5 % of the
  rows. A mean over all rows therefore hides how well the model handles the decisions that matter most for
  congestion; this plot makes it visible.
- **Bars of the held-out splits much higher than validation**: poor generalization for that kind of decision.
  Held-out scenarios can also be harder by nature (e.g. deeper cuts), so compare with the expert's cut depth
  (plot 4, `metrics.json`).
- **High error on raises**: the model does not recover the rate the way the expert does (too slow or too fast),
  which in closed loop costs throughput or causes oscillation.

## 4. `cut_depth.png`: how deep does the model cut?

Only the validation rows where the expert cut. Two step histograms of y on those rows: the expert's (blue) and
the model's (orange). The vertical line is 0 (keep).

- The expert's distribution has two parts: **halvings** at −1 (first cut of a flow, when DCQCN's α is 1) and many
  **small cuts** around −0.05 to −0.1 (later cuts, small α).
- **Good**: the model's histogram matches both parts.
- **Model shifted towards 0, halvings smeared over −1 … −0.3**: the averaging effect of a squared-error regression.
  Where the features do not determine exactly *how deep* or *in which interval* the expert cuts, the network
  outputs the average, which is shallower than any single cut. Addressed by the loss (e.g. asymmetric penalties
  on cut rows), sample weights (`cut_weight`), or a two-headed output (cut or not, plus depth).
- **Model mass right of 0** on these rows: cuts the model missed entirely.

## 5. `per_scenario.png`: which traffic patterns are hard?

Two bar charts with one row per scenario, sorted by error: **mean absolute error of y** (left) and **cut
recall** (right). Blue = trained scenarios (validation seeds), orange = held-out scenarios.

- Shows whether the overall numbers hide a scenario the model handles badly.
- **Held-out scenarios at the level of the trained ones**: the model generalizes to unseen traffic. Much worse:
  the training scenarios do not cover what that scenario does.
- Scenarios with sudden load changes (bursts, waves of flows) tend to be harder than steady ones.
- A scenario without congestion (`rdma_one2one`) has no expert cuts: tiny error, no recall ("no expert cuts").

## 6. `flow_example.png`: what the decisions look like over time

The validation flow with the most expert cuts, with all its inference points (not only the rows sampled for
training). The title names its scenario, link delay, ECN setting and seed.

- **Top**: the expert's rate over the whole flow (log scale), with the zoom window shaded. It shows the flow's
  phases: start at line rate, the first deep cut, recovery and the steady state with small cuts.
- **Middle (2 ms zoom)**: the expert's rate (blue steps) and, as orange dots, the rate the model would step to
  from the expert's rate at each inference point (`rate × 2^y`). Dots on the steps: the model makes the same
  decision.
- **Bottom (same 2 ms)**: the decisions themselves, the expert's y (blue) and the model's y (orange), one point per
  inference point (every ~16 µs).

What to look for:
- **Model cuts one or two points before or after the expert**, or spreads one cut over several intervals: a
  timing offset. The features describe the congestion, but not exactly in which 16 µs interval DCQCN's timer
  fires. In closed loop, a spread-out cut can still have a similar overall effect; the ns-3 test decides.
- **Small model outputs where the expert keeps** (e.g. ±0.02 around cuts): noise that adds up in closed loop.
- **Missing or much shallower drops** in the middle panel: the cut-depth problem of plot 4, in time.

Because of teacher forcing, every dot starts from the expert's real rate; this plot does not show the trajectory
the model would produce on its own.

## Which plot answers which question

| Question | Plot |
|---|---|
| Is training still improving, or overfitting? | 1 |
| Does the model get single decisions right, and which ones not? | 2, 3 |
| Are its cuts deep enough? | 4 |
| Does it generalize to unseen traffic or base RTTs? | 2, 3, 5 (held-out splits) |
| Is a specific scenario a problem? | 5 |
| Does it cut at the right time, and how noisy is it? | 6 |
| Does it work as a congestion controller? | none: ns-3 closed loop, then hardware |

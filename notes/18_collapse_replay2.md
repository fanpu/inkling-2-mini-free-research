# 18. Replaying the late collapse with four runs per arm

None of 12 runs from the regenerated step-150 state went above loss 2 in steps 151 to 250. That holds for the original settings, for gradient clipping at 1500 and for half the learning rate, four runs each. Every run ended at k = 4 accuracy 1.00. The three arms also spiked about equally often. Steps with loss above 0.1 numbered 2 to 6 of 100 at the original settings, 1 to 8 with clipping and 3 to 8 at half the learning rate. So this state is much calmer than the one note 14 replayed, and it cannot show whether clipping or a smaller step prevents a collapse. One batch stands out. The step-185 batch gave a loss above 0.1 in 11 of the 12 runs. Code is in `scripts/20_collapse_replay2.py`, outputs in `artifacts/e2_collapse2/`, numbers in `artifacts/e2_collapse2/tables.json`.

## Question

Note 14 replayed the step-184 collapse of `sgd_k4_s0_long` from its step-150 state with one run per arm. The two full-step replays spiked often (19 and 21 of 50 steps above loss 0.1), and one of them went above loss 2. Clipping and half the learning rate gave 5 or 6 spikes and no loss above 0.49. With one run per arm and a nondeterministic training service, that difference could be chance. Does it hold with four runs per arm?

The original step-150 state has expired (note 17). This note therefore starts from the state note 17 regenerated with the same settings. That is a different state, and the comparison is self-contained within it.

## Setup

Every run loads `tinker://138b7104-a35d-5c26-8ee2-b89d87c4b041:train:0/weights/det_regen_s150-s150` with its optimizer state, as in note 14. It then trains steps 151 to 250 on k = 4 only and evaluates k = 4 once at step 250 on 30 examples. There is no adapter export and no state save. The shared settings are those of the original run. They are AdamW with $\epsilon = 10^4$ and learning rate 2.9, so $\eta_{\text{eff}} = 2.9/10^4 = 2.9 \times 10^{-4}$, $\beta_1 = 0.9$, $\beta_2 = 0.95$, weight decay 0, rank 8, LoRA seed 0, batch 32 and data seed 1. Every run therefore sees the same batches in the same order.

| Arm | Change from the original settings |
|---|---|
| exact | none |
| clip | `grad_clip_norm` 1500 |
| half | learning rate 1.45, so $\eta_{\text{eff}} = 1.45 \times 10^{-4}$, with $\epsilon$ still $10^4$ |

The 12 runs went one at a time in the order exact, clip, half, exact, clip, half and so on. A slow drift in the service over the roughly four hours of runs would then spread across the arms and not line up with one of them. The only harness change is a `final_export` field in `Config` of `scripts/train_lib.py`. It defaults to on, so earlier scripts behave as before.

A step's loss is the mean loss on that step's batch, computed before that step's update. A spike is a step with loss above 0.1. A run goes above loss 2 if any step from 151 to 250 does. A lasting collapse means the loss at step 250 is still above 2.

### How calm the state was to begin with

The regenerated state already spiked less than the original before step 150. From `tables.json` (context block), steps 101 to 150 had 11 spikes in the regenerated run and 20 in the original. The largest loss in that window was 0.761 and 0.623, and the median loss 0.030 and 0.049. Note 17 also gives $\lVert B \rVert_F$ at step 150 as 1.784 here against 1.914 in the original. A calmer state is the simplest reading of the results below.

## Results

Every run had the same loss at step 151, 0.01066469366196543. This repeats note 14 and note 17. The loaded state and the first forward pass are identical, and the paths split from the first update on. No run logged an API error or an SDK warning.

| Run | First step with loss above 2 | Lasting collapse | Largest loss (step) | Spikes, of 100 | Spikes in steps 151 to 200 | Median loss | k = 4 accuracy at 250 |
|---|---|---|---|---|---|---|---|
| exact 0 | none | no | 0.433 (190) | 5 | 5 | 0.0043 | 1.00 |
| exact 1 | none | no | 0.362 (190) | 6 | 6 | 0.0046 | 1.00 |
| exact 2 | none | no | 0.203 (185) | 2 | 2 | 0.0045 | 1.00 |
| exact 3 | none | no | 0.302 (195) | 3 | 3 | 0.0041 | 1.00 |
| clip 0 | none | no | 0.222 (185) | 1 | 1 | 0.0037 | 1.00 |
| clip 1 | none | no | 0.287 (185) | 1 | 1 | 0.0040 | 1.00 |
| clip 2 | none | no | 0.422 (199) | 8 | 6 | 0.0057 | 1.00 |
| clip 3 | none | no | 0.175 (185) | 1 | 1 | 0.0034 | 1.00 |
| half 0 | none | no | 0.268 (185) | 3 | 3 | 0.0035 | 1.00 |
| half 1 | none | no | 0.255 (195) | 3 | 2 | 0.0045 | 1.00 |
| half 2 | none | no | 0.264 (199) | 3 | 3 | 0.0045 | 1.00 |
| half 3 | none | no | 0.290 (195) | 8 | 3 | 0.0080 | 1.00 |

| Arm | Runs above loss 2 | Lasting collapses | Spikes per run, mean (range) | Largest loss, range | Median loss, range |
|---|---|---|---|---|---|
| exact | 0 of 4 | 0 of 4 | 4.0 (2 to 6) | 0.203 to 0.433 | 0.0041 to 0.0046 |
| clip | 0 of 4 | 0 of 4 | 2.75 (1 to 8) | 0.175 to 0.422 | 0.0034 to 0.0057 |
| half | 0 of 4 | 0 of 4 | 4.25 (3 to 8) | 0.255 to 0.290 | 0.0035 to 0.0080 |

![Train loss by step for each run, one row per arm, on a log axis](../artifacts/e2_collapse2/loss_by_arm.png)

- **No run collapsed.** Not one of the 1200 steps had a loss above 0.433. The loss fell over the 100 steps in every run, and most spikes came before step 200.
- **The arms overlap.** The spike-count ranges overlap almost completely. Three of four clip runs had a single spike, but the fourth had 8, more than any exact run. The half arm had the narrowest range of largest loss (0.255 to 0.290). With four runs per arm these are descriptions of the sample. They do not show that one setting spikes less than another.
- **This state is calmer than note 14's.** Over the same window of steps 151 to 200, the exact runs here had 2 to 6 spikes. Note 14 counted 26 for the original run and 21 and 19 for its two exact replays (`artifacts/e2_collapse/replay_tables.json`). The clip and half runs here had 1 to 6 spikes in that window, against 6 and 5 for note 14's single clip-1500 and half-step runs.
- **One batch spikes in nearly every run.** The batch of step 185 gave a loss above 0.1 in 11 of the 12 runs (`runs_above_0.1_by_step` in `tables.json`). The next most common step was 195, with 6 runs. In note 14, the step-185 loss was above 0.1 in 5 of the 6 runs that used data seed 1. Those were the original (0.370), A (0.261), A2 (0.560), clip 150 (0.198) and half step (0.490). The clip-1500 run had 0.003. So part of the spiking is tied to particular batches and not only to the step size.

## What four runs per arm can and cannot establish

Established, for this state.

- From the regenerated step-150 state, 100 steps at the original settings did not collapse in 4 of 4 runs. The same is true for clipping at 1500 and for half the learning rate.
- One batch, that of step 185, raises the loss above 0.1 in almost every run from either state.

Not established.

- **How rare a collapse is from this state.** Zero collapses in four runs still allows a per-run collapse probability up to 0.53 at 95% confidence. This is the exact one-sided binomial bound $1 - 0.05^{1/4}$. Pooling all 12 runs would assume the arms behave alike, which is the question being asked.
- **Whether clipping or a smaller step reduces spikes.** The spike-count ranges per arm (2 to 6, 1 to 8 and 3 to 8) overlap, and four runs per arm give no basis for a significance claim. The large gap in note 14 between full-step replays and the clip or half runs does not reappear here, because the full-step runs here barely spike.
- **Why this state is calmer.** The regenerated run spiked less already in steps 101 to 150 and has a smaller adapter at step 150 (1.784 against 1.914). Whether that is the cause, or whether the original run's state was an unlucky draw, would take more regenerated states to tell.
- **What happens after step 250.** The original run collapsed at step 184, inside this window. These runs say nothing about later steps.

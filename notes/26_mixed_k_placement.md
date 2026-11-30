# 26. A mixed hop-count adapter puts its middle-of-loop weight between the $k = 2$ and $k = 4$ adapters

Trained on a mix of $k = 2, 3, 4$ from ordinary first batches, a converged adapter has middle share $M$ between 0.513 and 0.564 over four runs on three data seeds (mean 0.542). The converged $k = 2$ adapter has 0.476 and the converged $k = 4$ adapters have 0.603 and 0.643. All four mixed values lie between those two ends, 0.038 to 0.088 above $k = 2$ and 0.039 to 0.130 below $k = 4$. Each single gap is one to two times the rerun noise of 0.056 (D-029), and the pilot run is within that noise of $k = 2$, so "between" holds for the group of four, not for every run on its own. Note 22's value of 0.467 to 0.475, which matched $k = 2$, came from the outlier first batch of data seed 24 (note 24) and does not hold on ordinary data seeds. Code is in `scripts/28_mixed_k_placement.py`, numbers in `artifacts/mixed_k_placement/tables.json`.

## Definitions

The model has 24 layers, and layers 6 to 17 run three times with shared weights (note 01). For each layer $\ell$, $\lVert B_\ell \rVert_F^2$ is the squared Frobenius norm of the LoRA $B$ matrices summed over that layer's modules, with `lm_head` excluded. The looped share is
$$S = \frac{\sum_{\ell=6}^{17} \lVert B_\ell \rVert_F^2}{\sum_{\ell=0}^{23} \lVert B_\ell \rVert_F^2},$$
and the middle share is the part of the looped weight in the middle third of the loop,
$$M = \frac{\sum_{\ell=10}^{13} \lVert B_\ell \rVert_F^2}{\sum_{\ell=6}^{17} \lVert B_\ell \rVert_F^2}.$$
If the looped weight were spread evenly, $M$ would be $4/12 = 0.333$. "Total $\lVert B \rVert_F$" is the square root of the denominator of $S$.

## What existed already

Two SGD-mode mixed adapters at the same rate on data seed 1 had already met the stopping rule used here ($k = 2$, 3 and 4 each at least 28 of 30 on the fixed seed-2026 eval sets). They are the pilot of note 10 (no clipping) and the clipped data-seed-1 run of note 23. The clipped run's step-150 state, saved with a 24 h TTL, had not expired, and its TTL was extended to 30 days. A third data-seed-1 mixed run (LoRA seed 1, note 12) stopped at step 100 with $k = 4$ at 0.87, so it is shown but not counted as converged.

## New runs

Two new runs used note 22's settings with an ordinary data seed. That is AdamW with $\epsilon = 10^4$ and learning rate 2.9, which acts as SGD with momentum at effective rate $2.9 \times 10^{-4}$ (note 10), rank 8, LoRA seed 0, batch 32 with $k = 2, 3, 4$ in equal parts, weight decay 0 and `grad_clip_norm` 1500. Evals ran at steps 50, 100, 125 and then every 25 steps, and a run stopped at the first eval where all three trained $k$ reached 28 of 30, or at step 250. Adapter stats were exported after step 1 and step 150 and at the final step, and each 371 MB adapter file was deleted once its stats were computed.

- **Data seed 2** stopped at step 125 with accuracy 1.00, 1.00 and 0.97 on $k = 2$, 3 and 4. It never reached step 150, so it has exports at steps 1 and 125 only. Its step-1 gradient norm was 1927, so clipping scaled the first update by $1500/1927 = 0.78$, and no later step was clipped.
- **Data seed 3** stopped at step 150 with 1.00, 1.00 and 0.97. The final export reused the step-150 stats. Its step-1 gradient norm was 1440, below the clip, and step 109 was the only clipped step (norm 1951).

Both first updates are ordinary under D-032. Their $S$ is 0.944 and 0.939, inside the 0.939 to 0.950 range of note 24's 22 ordinary first batches, and their prelude shares (layers 0 to 5) are 0.048 and 0.054. Neither run had a batch loss above 2 after its loss first fell below 1 (steps 26 and 22). The two runs took 1643 s and 1783 s of wall time.

## Results

| Adapter | Trained on | Data seed | Clip | Step | Total $\lVert B \rVert_F$ | $S$ | $M$ | Acc. $k=2, 3, 4$ |
|---|---|---|---|---|---|---|---|---|
| $k = 2$, LoRA seed 0 | $k = 2$ | 1 | none | 250 | 1.094 | 0.950 | 0.476 | 1.00 |
| $k = 4$, LoRA seed 0 | $k = 4$ | 1 | none | 150 | 1.913 | 0.960 | 0.603 | 1.00 |
| $k = 4$, LoRA seed 1 | $k = 4$ | 1 | none | 150 | 1.760 | 0.956 | 0.643 | 1.00 |
| $k = 4$, LoRA seed 1 | $k = 4$ | 1 | none | 250 | 1.804 | 0.956 | 0.644 | 1.00 |
| Mixed pilot (note 10) | $k = 2, 3, 4$ | 1 | none | 150 | 2.120 | 0.950 | 0.513 | 1.00, 1.00, 0.97 |
| Mixed (note 23) | $k = 2, 3, 4$ | 1 | 1500 | 150 | 1.794 | 0.956 | 0.546 | 1.00, 1.00, 0.97 |
| Mixed, new | $k = 2, 3, 4$ | 2 | 1500 | 125 | 1.753 | 0.950 | 0.546 | 1.00, 1.00, 0.97 |
| Mixed, new | $k = 2, 3, 4$ | 3 | 1500 | 150 | 1.784 | 0.960 | 0.564 | 1.00, 1.00, 0.97 |
| Mixed, LoRA seed 1 (note 12), not converged | $k = 2, 3, 4$ | 1 | none | 100 | 1.930 | 0.942 | 0.507 | 1.00, 1.00, 0.87 |
| Mixed (note 22), outlier first batch | $k = 2, 3, 4$ | 24 | 1500 | 150 | 1.792 | 0.832 | 0.467 | 1.00, 1.00, 0.93 |
| Mixed (note 22), outlier first batch | $k = 2, 3, 4$ | 24 | 1500 | 250 | 1.866 | 0.844 | 0.475 | 1.00, 1.00, 0.97 |

All rows use LoRA seed 0 unless named. Accuracy is on 30 eval examples per condition at the step shown. Single-$k$ adapters in the table score 1.00 on their own $k$ and 0.00 on the other two.

![Middle share against total B norm](../artifacts/mixed_k_placement/middle_share_vs_norm.png)

How the four converged ordinary mixed adapters compare.

- **Against $k = 2$.** $M$ is higher by 0.038 (pilot), 0.070, 0.071 and 0.088. The three clipped runs are 1.3 to 1.6 times the rerun noise above $k = 2$, and the pilot is inside it.
- **Against $k = 4$.** $M$ is lower than the seed-0 $k = 4$ adapter at step 150 by 0.039 to 0.090 and lower than the seed-1 adapter by 0.078 to 0.129. Only the pilot's gap to the seed-1 adapter (0.129) exceeds twice the rerun noise.
- **Position.** Measured as $(M - M_{k=2}) / (\bar M_{k=4} - M_{k=2})$, with $\bar M_{k=4} = 0.623$ the mean of the two step-150 $k = 4$ values, the pilot and the data-seed-1, 2 and 3 clipped runs sit at 0.26, 0.48, 0.48 and 0.60 of the way from $k = 2$ to $k = 4$.
- **Spread between mixed runs.** The four values span 0.051, about the rerun noise. The three clipped runs on data seeds 1, 2 and 3 span 0.018.

## Against noise and confounds

- **Rerun noise.** Identical configs differed by up to 0.056 in $M$ at step 100 (note 12). The $k = 4$ seed gap at step 150 is 0.039. No single mixed-to-single pair here is more than 2.3 times the rerun noise, so the placement of any one run between the two ends is not established. The statement rests on all four falling in the same interval.
- **Data seeds.** The mixed runs cover data seeds 1, 2 and 3. Every single-$k$ adapter used data seed 1, so how much single-$k$ $M$ moves across data seeds at convergence is unmeasured.
- **Norm.** The mixed adapters (total norm 1.75 to 2.12) match the converged $k = 4$ adapters in size (1.76 to 1.91), and at that size they hold less weight mid-loop. They do not match the $k = 2$ adapter, which stopped growing at 1.094, so no matched-norm comparison with $k = 2$ exists. Within each $k = 4$ run $M$ rose with norm and accuracy, and the seed-0 $k = 4$ adapter at step 100 (norm 1.629, $k = 4$ accuracy 0.83) had $M = 0.566$, just above the mixed range. So a mixed adapter at convergence looks like a $k = 4$ adapter partway through learning, and these runs cannot say whether hop count, training stage or step size sets $M$ (D-028).
- **Stage.** The mixed runs met the stopping rule at step 125 or 150, the $k = 4$ runs at 100 to 150 and the $k = 2$ run by step 50.
- **Clipping.** It scaled one update in each clipped run (step 1 for data seeds 1 and 2, step 109 for data seed 3). The unclipped pilot has the lowest $M$ of the four, but one unclipped run cannot separate clipping from noise.

## What is and is not established

Established for LoRA seed 0, rank 8 and SGD mode at effective rate $2.9 \times 10^{-4}$.

- On ordinary first batches, a converged mixed $k = 2, 3, 4$ adapter has $M$ between 0.513 and 0.564, in four runs over three data seeds.
- All four lie above the $k = 2$ adapter (0.476) and below both converged $k = 4$ adapters (0.603 and 0.643). As a group they sit between the two, at about the size of a converged $k = 4$ adapter.
- Note 22's claim that the mixed adapter has the $M$ of the $k = 2$ adapter does not hold on ordinary data seeds. It came from data seed 24's outlier first batch.

Not established.

- That any single mixed run differs from $k = 2$ or from $k = 4$ beyond rerun noise. The gaps are 0.7 to 2.3 times that noise.
- Why mixed sits between. Hop count, training stage and norm are confounded (D-028).
- Whether single-$k$ $M$ would move with the data seed. Single-$k$ runs exist only for data seed 1.
- Other LoRA seeds for the new runs. Only the note 12 mixed run used LoRA seed 1, and it did not converge.

## Files

- `scripts/28_mixed_k_placement.py` with subcommands `train d2`, `train d3`, `ttl` and `analyze`. The harness change is in `scripts/train_lib.py`. When the final step is also an export step, the final stats reuse that export and skip a second download.
- `artifacts/mixed_k_placement/tables.json` holds every number above. `artifacts/mixed_k_placement/middle_share_vs_norm.png` is the figure.
- `artifacts/mixed_k_placement/mixk_s0_d2_clip/` and `artifacts/mixed_k_placement/mixk_s0_d3_clip/` hold the train logs, eval rows and adapter stats. No weights are kept.
- `artifacts/mixed_k_placement/saved_states.json` lists the three final states that now have a 30-day TTL (from 2026-11-30): `tinker://05673aac-3b94-54a4-9fad-d669d343902b:train:0/weights/mixk_s0_d1_clip-s150`, `tinker://38dc9c51-7e9d-5f76-af2a-651000023631:train:0/weights/mixk_s0_d2_clip-s125` and `tinker://91229bbf-28ec-50f0-8fdc-7d9dd5e5f47c:train:0/weights/mixk_s0_d3_clip-s150`.

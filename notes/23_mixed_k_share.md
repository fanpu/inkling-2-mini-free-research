# 23. The low looped share of the mixed-$k$ run comes from its first batch, not from clipping

The data seed explains the low looped share $S$ of note 22, and clipping does not. Without clipping, data seed 24 again gives $S = 0.834$ at step 150 (0.832 with clipping). With clipping, data seed 1 gives $S = 0.956$, inside the 0.942 to 0.960 of the earlier adapters. The effect is already present after one update. The first update on the first batch of data seed 24 has $S = 0.689$ and puts 0.307 of its squared norm in layers 0 to 5, where the step-1 updates of seven earlier data-seed-1 runs have $S$ between 0.930 and 0.943. The step-1 profile then persists through training. This rests on one run per arm and one first batch of data seed 24. Code is in `scripts/25_mixed_k_share.py`, numbers in `artifacts/mixed_k_share/compare.json`.

## What was compared

$S$ is the share of the squared $B$ norm (summed over modules, `lm_head` excluded) that sits in the looped layers 6 to 17, as in notes 12 and 22. "Prelude share" is the share in layers 0 to 5.

The free comparison of configs came first. Every earlier SGD-mode run started from scratch used data seed 1, including both earlier mixed runs (the pilot of note 10 and the LoRA-seed-1 mix of note 12). Apart from that, note 22's run matches the pilot in train conditions ($k = 2, 3, 4$), optimizer (AdamW with $\epsilon = 10^4$, lr 2.9, so effective rate $2.9 \times 10^{-4}$), rank 8, batch 32 and LoRA seed 0. It differs in data seed (24 against 1), in clipping (1500 against none), in length (250 against 150 steps) and in which evals and exports ran, and exports and evals do not change the weights. The earlier runs also exported after step 1, and in those runs the step-1 profile already predicts the final one. Its cosine with the final per-layer profile is 0.957 to 0.9997 over six runs.

Two new 150-step runs then each changed one factor. Both use note 22's settings otherwise.

1. `mixk_s0_d24_noclip` keeps data seed 24 and drops clipping. It also exported the adapter after step 1, which costs one extra 371 MB download and gives the step-1 profile of data seed 24's first batch.
2. `mixk_s0_d1_clip` keeps clipping at 1500 and uses data seed 1.

Adapter files were deleted as soon as their stats were computed.

## Results

| Adapter | Data seed | Clip | Step | $\lVert B \rVert_F$ | $S$ | Prelude share | $M$ |
|---|---|---|---|---|---|---|---|
| Note 22 run | 24 | 1500 | 150 | 1.792 | 0.832 | 0.157 | 0.467 |
| Note 22 run | 24 | 1500 | 250 | 1.866 | 0.844 | 0.145 | 0.475 |
| New, no clipping | 24 | none | 1 | 0.599 | 0.689 | 0.307 | 0.358 |
| New, no clipping | 24 | none | 150 | 2.538 | 0.834 | 0.160 | 0.534 |
| New, clipping | 1 | 1500 | 150 | 1.794 | 0.956 | 0.034 | 0.546 |
| Pilot mix (note 10) | 1 | none | 1 | 0.593 | 0.942 | 0.051 | 0.475 |
| Pilot mix (note 10) | 1 | none | 150 | 2.120 | 0.950 | 0.042 | 0.513 |
| Mix, LoRA seed 1 (note 12) | 1 | none | 1 | 0.565 | 0.933 | 0.060 | 0.482 |
| Mix, LoRA seed 1 (note 12) | 1 | none | 100 | 1.930 | 0.942 | 0.049 | 0.507 |

All rows use LoRA seed 0 except the last two. $M$ is the share of the looped squared norm in layers 10 to 13 (note 12).

![Per-layer share of squared B norm after step 1 and at step 150](../artifacts/mixed_k_share/layer_share.png)

- **Clipping does not lower $S$.** Data seed 24 gives 0.834 without clipping and 0.832 with it. Data seed 1 gives 0.956 with clipping and 0.950 without.
- **The data seed does.** At step 150 the two data-seed-24 runs sit 0.116 to 0.124 below the two data-seed-1 runs. The extra weight is in layers 0 to 5 and layer 6 in both data-seed-24 runs (figure, right).
- **The first update already shows it.** After step 1, data seed 24 puts 0.307 of the squared norm in layers 0 to 5, against 0.048 to 0.060 in the step-1 exports of the seven data-seed-1 runs (mixed, $k = 2$, $k = 4$ and reverse, LoRA seeds 0 and 1). The step-1 profile has cosine 0.965 with the same run's step-150 profile and 0.969 with note 22's. Later updates moved $S$ from 0.689 up to 0.834 but did not remove the difference.
- **The first gradient is the same size for both seeds.** The server reported unclipped gradient norms of 1972 (note 22, data seed 24) and 2037 (the new data-seed-1 run) at step 1. Over steps 2 to 150 or 250 the median was 121 and 215, with largest values of 1362 and 1281. In SGD mode the update is proportional to the gradient, so the step-1 norm also follows from the step-1 export as $\lVert \Delta B \rVert_F / \eta_{\text{eff}}$. That gives 2065 for data seed 24 and 2044 for the pilot, within 4.7% and 0.4% of the reported values.

## Against noise

Between reruns with identical config, $S$ differed by 0.0016 and 0.0079 (the 100-step and 250-step $k = 4$ runs compared at step 100, LoRA seeds 0 and 1). Between LoRA seeds it differed by 0.004 to 0.011. Across the seven data-seed-1 step-1 exports it spans 0.930 to 0.943. A single gradient readout differs between identical calls by 7.9% in relative norm overall and 11.1% in layers 0 to 5 (note 17). A prelude share of 0.307 against at most 0.060 is about 2.3 times larger in norm, far outside 11%.

The step-150 gap between data seeds (0.116 to 0.124) is more than ten times the largest rerun or seed gap. The gap between clipped and unclipped runs at the same data seed (0.002 for seed 24, 0.006 for seed 1) is within it.

## Side observations

- **The loss of the one-hop skills is not tied to the low $S$.** At step 150, $k = 1$ and reverse accuracy were 0.13 and 0.57 for note 22's run, 0.67 and 0.13 for the new data-seed-24 run, 0.70 and 0.23 for the new data-seed-1 run, and 0.90 and 1.00 for the pilot. So the clipped data-seed-1 run lost reverse with a high $S$, while the pilot with the same data seed kept it. On 30 examples per condition, these move a lot between runs that differ only by clipping or by service noise.
- **The unclipped data-seed-24 run spiked once during learning.** Its batch loss reached 2.041 at step 54, after 0.329 at step 50, and was 0.393 at step 55. This was before convergence (it scored 0.73 on $k = 4$ at step 100), so D-029's exclusion of exports after a loss above 2 at convergence does not apply to its step-150 export. Its final loss was 0.008 and it scored 0.87 on $k = 4$ at step 150. It also grew larger than the others ($\lVert B \rVert_F = 2.538$ against 1.79 to 2.12), and its $S$ still matches note 22's.

## What is and is not established

Established for these runs.

- Clipping at 1500 does not cause the low $S$ of note 22.
- Changing the data seed from 24 to 1 restores $S$ to the range of the earlier adapters, and the step-1 update on data seed 24's first batch already has the low $S$.

Not established.

- **Whether it is the first batch or data seed 24's batches in general.** The step-1 profile points to the first batch, and later updates partly undo it, but no run used data seed 24 with a different first batch.
- **How common such batches are.** Only one first batch from a data seed other than 1 has been measured. A step-1 export from a few more data seeds would show whether data seed 24 is unusual or data seed 1 is.
- **What in the batch causes it.** The step-1 batch losses give no obvious lead. They are 2.59, 5.12 and 5.55 on the $k = 2$, 3 and 4 parts for data seed 24, against 3.64, 6.72 and 4.55 for data seed 1. Per-example losses and gradients at step 1 were not measured.
- **Run-to-run spread with a fixed data seed.** Each arm has one run. Rerun noise is taken from note 12.

A further consequence is that $S$ and the profile comparisons of notes 10 and 12 all share one data seed for the first batch. Their agreement with each other says nothing about how much the first batch moves $S$.

## Files

- `scripts/25_mixed_k_share.py` with subcommands `train noclip`, `train d1clip` and `compare`.
- `artifacts/mixed_k_share/compare.json` holds every number above, `artifacts/mixed_k_share/layer_share.png` the figure.
- `artifacts/mixed_k_share/mixk_s0_d24_noclip/` and `artifacts/mixed_k_share/mixk_s0_d1_clip/` hold the train logs, eval rows and adapter stats. No weights are kept. Saved states have the default 24 h TTL.

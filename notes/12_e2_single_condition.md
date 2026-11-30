# 12. E2 single-condition runs in SGD mode (H3), partial

H3 cannot be decided from these runs. Training on $k=2$ only and $k=4$ only put the same looped share in the adapter ($S = 0.951$ and $0.952$), against $0.931$ for reverse only. H3 predicts $S(k{=}4) > S(k{=}2) > S(\text{reverse})$. The first gap is $0.0008$, so these runs show no hop-count effect between $k=2$ and $k=4$. The second gap ($0.020$) points the predicted way but already appears in the step-1 update, and there is no seed-to-seed estimate to judge it against. The seed-1 runs did not finish (see Seed replication). Code is in `scripts/13_e2_single_condition.py`, outputs in `artifacts/e2_single/`.

## Setup

SGD mode per note 10 ($\epsilon = 10^4$, $\eta_{\text{eff}} = 2.9 \times 10^{-4}$), rank 8, batch 32, LoRA seed 0, data seed 1, weight decay 0, fixed 100 steps with early stop off. $S$ is the share of squared norm in layers 6 to 17, $R$ the mean looped over mean unlooped per-layer norm, "effective" means $\frac{\alpha}{r} BA$. No run sat at chance for all 100 steps, so no run was repeated at $1.7 \times 10^{-4}$. The $k=4$ run stayed near $\ln 26$ (loss 3.10 to 3.25) up to step 50 and fell to 0.95 by step 100.

## Where the adapter sits

| Run | $S_B$ | $S_{\text{eff}}$ | $R_B$ | $R_{\text{eff}}$ | $B$ L6/L5 | $B$ L18/L17 | Peak layer | $\lVert B \rVert_F$ | $S_B$ at step 1 |
|---|---|---|---|---|---|---|---|---|---|
| $k=2$ only | 0.951 | 0.946 | 4.72 | 4.54 | 2.19 | 0.13 | 11 | 1.13 | 0.940 |
| $k=4$ only | 0.952 | 0.946 | 4.63 | 4.50 | 2.15 | 0.13 | 12 | 1.66 | 0.943 |
| Reverse only | 0.931 | 0.926 | 4.03 | 3.93 | 2.59 | 0.13 | 11 | 0.53 | 0.930 |
| Pilot mix (150 steps) | 0.950 | 0.944 | 4.70 | 4.53 | 2.17 | 0.12 | 12 | 2.12 | 0.942 |

Attention and MLP experts agree to within 0.02 of the "all" value in every run (table in `single_tables.json`).

Share of squared $B$ norm by block. The loop columns are shares of the looped total, so they show where weight sits inside the loop.

| Run | Prelude 0 to 5 | Coda 18 to 23 | Loop 6 to 9 | Loop 10 to 13 | Loop 14 to 17 | Loop centroid |
|---|---|---|---|---|---|---|
| $k=2$ only | 0.040 | 0.009 | 0.214 | 0.483 | 0.303 | 11.87 |
| $k=4$ only | 0.037 | 0.011 | 0.188 | 0.571 | 0.240 | 11.78 |
| Reverse only | 0.058 | 0.011 | 0.352 | 0.409 | 0.239 | 10.99 |
| Pilot mix | 0.042 | 0.008 | 0.214 | 0.513 | 0.273 | 11.75 |

![Per-layer profiles](../artifacts/e2_single/profile_single_condition.png)

Cosines between 24-layer $B$ profiles are 0.987 ($k=2$, $k=4$), 0.985 ($k=2$, reverse), 0.964 ($k=4$, reverse) and 0.998 ($k=2$, pilot).

## Differences, with the noise they need

| Difference | $\Delta S_B$ | $\Delta$ share of loop in 10 to 13 | $\Delta$ share of loop in 6 to 9 |
|---|---|---|---|
| $k=4$ minus $k=2$ | +0.001 | +0.088 | −0.026 |
| $k=2$ minus reverse | +0.020 | +0.074 | −0.138 |
| $k=4$ minus reverse | +0.021 | +0.162 | −0.164 |
| Seed 1 minus seed 0, any condition | not measured | not measured | not measured |

Without a seed spread none of these can be called real. The reverse gaps are already in the step-1 update ($S = 0.930$ against 0.940 and 0.943, loop 6 to 9 share 0.35 against 0.22 and 0.25), so they describe the gradient at initialisation more than what training added. The $k=4$ shift toward layers 10 to 13 grew during training. At step 1 its middle-third share was 0.47, the same as $k=2$, and its final profile has cosine 0.985 with its step-1 profile against 0.999 for $k=2$ and reverse.

## Accuracy and hops applied

| Run, step 100 | $k=1$ | $k=2$ | $k=3$ | $k=4$ | $k=6$ | Reverse |
|---|---|---|---|---|---|---|
| $k=2$ only | 0.60 | 1.00 | 0.00 | 0.00 | 0.00 | 1.00 |
| $k=4$ only | 0.07 | 0.00 | 0.33 | 0.60 | 0.00 | 0.23 |
| Reverse only | 1.00 | 0.53 | 0.07 | 0.00 | 0.00 | 1.00 |
| Pilot mix | 0.97 | 1.00 | 0.83 | 0.60 | 0.00 | 1.00 |

![Accuracy by step](../artifacts/e2_single/accuracy_by_step.png)

Each run applies a hop count close to the one it trained on. The $k=2$ adapter applies two hops on 30 of 30 prompts for $k = 3$ and $k = 4$, 29 of 30 for $k=6$, and 12 of 30 for $k=1$, while it inverts reverse in 30 of 30. The $k=4$ adapter applies 3 to 5 hops on 30 of 30 prompts at $k = 2, 3, 4$ and $6$, applies two hops on 21 of 30 at $k=1$, and answers reverse with the forward image in 23 of 30. The reverse adapter keeps $k=1$ and reverse at 30 of 30 and applies one or two hops on the deeper conditions.

## Seed replication

Not available. The seed-1 mix run was stopped at step 65 when its background job hit the time limit. At step 50 it scored 0.80, 0.97, 0.77, 0.70, 0.07, 0.97 on $k = 1, 2, 3, 4, 6$ and reverse, against 0.93, 0.93, 0.80, 0.73, 0.07, 0.97 for the pilot. The two differ by at most 0.04 except at $k=1$ (0.13). Whether $S = 0.95$ replicates is open, because its final adapter was never exported.

## Limits

- One seed per condition. The adapters moved different distances ($\lVert B \rVert_F$ from 0.53 to 1.66).
- 30 eval examples per condition (standard error at most 0.09).
- No API errors, rate limits or SDK warnings were logged in the three finished runs.

## Update 2026-11-27, LoRA seed 1 runs

The resumed chain finished the three seed 1 runs. The table and differences below come from `scripts/13_e2_single_condition.py analyze` and are stored in `artifacts/e2_single/single_tables.json`.

| Run (seed 1, 100 steps) | $S$ | $R$ | L6/L5 | L18/L17 | Peak | $\lVert B\rVert_F$ | Final accuracy k1, k2, k3, k4, k6, reverse |
|---|---|---|---|---|---|---|---|
| mix of k = 2, 3, 4 | 0.942 | 4.42 | 2.59 | 0.15 | 11 | 1.93 | 0.97, 1.00, 1.00, 0.87, 0.03, 0.93 |
| k = 2 only | 0.945 | 4.51 | 2.50 | 0.15 | 11 | 1.08 | 0.83, 1.00, 0.00, 0.00, 0.00, 0.83 |
| k = 4 only | 0.940 | 4.24 | 2.64 | 0.16 | 12 | 1.47 | 0.03, 0.00, 0.10, 0.77, 0.03, 0.50 |

| Difference | $\Delta S$ | $\Delta$ share of loop in layers 10 to 13 |
|---|---|---|
| k = 4 minus k = 2, seed 0 | +0.0008 | +0.088 |
| k = 4 minus k = 2, seed 1 | -0.0052 | +0.075 |
| seed 1 minus seed 0, k = 2 | -0.0054 | -0.011 |
| seed 1 minus seed 0, k = 4 | -0.0114 | -0.025 |
| seed 1 mix (100 steps) minus pilot (150 steps) | -0.0082 | -0.007 |

What this adds.

- The pilot replicates with a second LoRA seed. The looped share is 0.942 against 0.950, and k = 1 and reverse stay at 0.97 and 0.93.
- H3 in its main form fails on two seeds. The k = 4 minus k = 2 difference in $S$ is +0.0008 and -0.0052. The seed to seed differences are as large or larger (0.005 to 0.011).
- The shift inside the loop replicates. A k = 4 adapter puts 0.075 to 0.088 more of its looped weight in layers 10 to 13 than a k = 2 adapter. The seed to seed differences in that share are 0.011 and 0.025. Two seeds suggest the shift is real. They do not establish it.
- Each single condition adapter again applies a fixed hop count. The seed 1 k = 2 adapter takes two hops on 30 of 30 prompts at k = 3 and k = 4. The seed 1 k = 4 adapter takes four or five hops on 30 of 30 prompts at k = 4.

Limits. Two seeds per condition, 30 eval examples, and the k = 4 adapters are not finished learning at step 100 (0.60 and 0.77 on k = 4).

## Update 2026-11-28, 250-step runs

The k = 4 shift toward the middle of the loop holds at convergence on both seeds. It cannot be checked at matched total $B$ norm, because the k = 2 adapter stops growing before a k = 4 adapter has learned anything. Code is in `scripts/15_single_condition_long.py`, numbers in `artifacts/e2_single/long_tables.json`, figure in `artifacts/e2_single/middle_share_vs_norm.png`.

Three runs repeat the 100-step setup above for 250 steps, with adapter exports after steps 50, 100, 150, 200 and 250. They are k = 4 with LoRA seeds 0 and 1, and k = 2 with LoRA seed 0. $M$ is the share of the looped squared $B$ norm that sits in layers 10 to 13,
$$M = \frac{\sum_{\ell=10}^{13} \lVert B_\ell \rVert_F^2}{\sum_{\ell=6}^{17} \lVert B_\ell \rVert_F^2},$$
where $\lVert B_\ell \rVert_F^2$ sums over the modules of layer $\ell$.

![Middle share against norm](../artifacts/e2_single/middle_share_vs_norm.png)

### Trajectories

| Run | Step | $\lVert B \rVert_F$ | $S$ | $M$ | Accuracy on own condition |
|---|---|---|---|---|---|
| k = 2, seed 0 | 50 | 1.059 | 0.948 | 0.476 | 1.00 |
| k = 2, seed 0 | 150 | 1.089 | 0.949 | 0.476 | 1.00 |
| k = 2, seed 0 | 250 | 1.094 | 0.950 | 0.476 | 1.00 |
| k = 4, seed 0 | 50 | 1.334 | 0.935 | 0.466 | 0.03 |
| k = 4, seed 0 | 100 | 1.629 | 0.950 | 0.566 | 0.83 |
| k = 4, seed 0 | 150 | 1.913 | 0.960 | 0.603 | 1.00 |
| k = 4, seed 0 | 200 (after collapse) | 4.754 | 0.970 | 0.650 | 0.07 |
| k = 4, seed 0 | 250 (after collapse) | 5.460 | 0.970 | 0.652 | 0.10 |
| k = 4, seed 1 | 50 | 1.268 | 0.927 | 0.473 | 0.03 |
| k = 4, seed 1 | 100 | 1.596 | 0.948 | 0.602 | 0.97 |
| k = 4, seed 1 | 150 | 1.760 | 0.956 | 0.643 | 1.00 |
| k = 4, seed 1 | 250 | 1.804 | 0.956 | 0.644 | 1.00 |

The k = 2 adapter has converged by step 50. Its norm grows by 3% from step 50 to 250 and $M$ stays at 0.476. The seed-1 k = 4 adapter converges by step 150 and changes little after (norm 1.760 to 1.804, $M$ 0.643 to 0.644). Its train loss over steps 151 to 250 has median 0.0017 and exceeds 0.1 on 2 of 100 steps. The seed-0 k = 4 run collapsed at step 184 (next section).

### The seed-0 k = 4 collapse

The seed-0 k = 4 run scored 1.00 on k = 4 at step 150 and then failed. The per-step train loss below is the mean over the batch of 32, taken from `sgd_k4_s0_long/train_log.jsonl`.

- Steps 101 to 150 had median loss 0.049, with 20 of 50 steps above 0.1.
- Steps 151 to 183 had median loss 0.010. 24 of the 33 steps lay between 0.0019 and 0.051. The other 9 were spikes of 0.155 (step 151), 0.150 (155), 0.314 (162), 0.307 (170), 0.259 (174), 0.340 (175), 0.183 (179), 0.235 (181) and 0.111 (182).
- Step 183 had loss 0.035. Step 184 had loss 5.649. A step's loss is computed before that step's update, so the weights broke in the update of step 183 or earlier.
- Step 185 had loss 0.370, then 2.539 (186), 3.318 (187) and 3.895 (189). The loss never came back. It was 3.295 at step 200 and stayed between 3.20 and 3.34 over steps 201 to 250, close to chance ($\ln 26 = 3.26$).
- Total $\lVert B \rVert_F$ went from 1.913 at step 150 to 4.754 at step 200 and 5.460 at step 250. Accuracy on k = 4 was 0.07 at step 200 and 0.10 at step 250.

No API errors or SDK warnings were logged in any of the three runs. The exports after steps 200 and 250 of this run are excluded from every comparison below. Note 14 replays the collapse from the step-150 state.

### Differences in $M$

| Comparison | $\lVert B \rVert_F$ of each | $\Delta M$ | $\Delta S$ |
|---|---|---|---|
| Converged, k = 4 seed 0 at 150 minus k = 2 at 250 | 1.913, 1.094 | +0.128 | +0.0102 |
| Converged, k = 4 seed 1 at 250 minus k = 2 at 250 | 1.804, 1.094 | +0.168 | +0.0065 |
| Closest norm, k = 4 seed 0 at 50 minus k = 2 at 250 | 1.334, 1.094 | −0.010 | −0.0142 |
| Closest norm, k = 4 seed 1 at 50 minus k = 2 at 250 | 1.268, 1.094 | −0.002 | −0.0221 |
| Seed 1 minus seed 0, k = 4, at 100 | 1.596, 1.629 | +0.037 | −0.0019 |
| Seed 1 minus seed 0, k = 4, at 150 | 1.760, 1.913 | +0.039 | −0.0042 |
| 250-step run minus 100-step run at step 100, k = 4 seed 0 | 1.629, 1.661 | −0.006 | −0.0016 |
| 250-step run minus 100-step run at step 100, k = 4 seed 1 | 1.596, 1.465 | +0.056 | +0.0079 |

"Converged" pairs the last stable export with accuracy at least 0.9 on the trained condition. "Closest norm" pairs the two stable exports (step 50 or later) with the nearest total norm.

What this shows.

- At convergence a k = 4 adapter puts 0.128 to 0.168 more of its looped weight in layers 10 to 13 than the k = 2 adapter. This is larger than at step 100 (0.075 to 0.088) and larger than the k = 4 seed gap at step 150 (0.039).
- The k = 2 adapter never grows past $\lVert B \rVert_F = 1.094$, and no k = 4 export at that size has learned k = 4. The closest pairs use k = 4 at step 50, when it scored 0.03 and its $M$ (0.466 and 0.473) equalled the k = 2 value (0.476). So a matched-norm comparison of two trained adapters is not possible with these runs.
- Within each k = 4 run, $M$ rises together with norm and with accuracy (for seed 1, 0.473, 0.602 and 0.643 at accuracy 0.03, 0.97 and 1.00). These runs cannot say whether the shift comes from learning four hops or from a larger update in general. The k = 2 run covers too small a range of norms (1.059 to 1.094) to show how $M$ would move with size.
- $S$ does not separate the conditions. The converged differences (+0.010 and +0.007) are of the size of the seed gaps.
- The two 250-step runs repeat the 100-step runs at step 100 to within 0.006 in $M$ for seed 0 and 0.056 for seed 1. The seed-1 runs scored 0.97 and 0.77 at step 100, so they were at different points of learning when compared.

Limits. One k = 2 seed at 250 steps, two k = 4 seeds of which one collapsed after step 150, 30 eval examples per condition.

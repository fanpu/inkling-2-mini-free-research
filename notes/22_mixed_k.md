# 22. Mixed hop-count training reads $k$ from the prompt, inside the trained range

An adapter trained on a mix of $k = 2, 3, 4$ reads the hop count from the prompt for those three values. On 200 fresh examples per $k$ from its step-250 state it is right on 200 of 200 at $k = 2$ and at $k = 3$ and on 195 of 200 at $k = 4$, where the $k = 4$ adapter of note 21 answered $f^4(s)$ for every $k \ge 3$. Outside the trained range it clamps to the nearest trained count. At $k = 1$ its most likely letter is $f^2(s)$ in 132 of 157 examples, and at $k = 5$ and $k = 6$ it is $f^4(s)$ in 175 of 181 and 185 of 193 (examples whose cycle through $s$ has at least 8 letters). Its middle share $M$ is 0.467 at step 150 and 0.475 at step 250. That equals the $k = 2$ adapter (0.476) and sits 0.13 to 0.18 below the converged $k = 4$ adapters (0.603 to 0.644), against a rerun noise of 0.056. Its looped share $S$ is 0.832 and 0.844, about 0.10 to 0.13 below the earlier SGD-mode adapters it is compared with here, including two earlier mixed runs (0.942 and 0.950). The missing share went to layers 0 to 5. This is one run, and the cause of the low $S$ is not identified. Code is in `scripts/24_mixed_k.py`, numbers in `artifacts/mixed_k/tables.json`.

## Setup

One training run, `mixk_s0_d24`, with the settings of `sgd_k4_s0_long` (note 12). That is AdamW with $\epsilon = 10^4$ and lr 2.9, which acts as SGD with momentum at effective rate $2.9 \times 10^{-4}$ (note 10), rank 8, LoRA seed 0, batch 32, weight decay 0. Two things differ.

1. Each batch mixes $k = 2, 3, 4$ in equal parts (10 or 11 of each, the extra examples rotating by step). This is the harness's existing mixed-condition sampler, the same one the pilot of note 10 used, so no harness change was needed for it.
2. The data seed is 24 (training examples from generator seeds $24 \times 10^6 + \text{step}$), and the gradient is clipped at norm 1500 (D-029).

Evals ran at steps 0, 50, 100, 150, 200 and 250 on the fixed seed-2026 eval sets, 30 examples per condition. A $k = 5$ set was added to the usual $k = 1, 2, 3, 4, 6$ and reverse. Adapter stats were exported after step 150 and at step 250, and each adapter file was deleted once its stats were computed. The only harness change is a backward-compatible option `state_ttl_steps` in `scripts/train_lib.py`, which gave the states at steps 150 and 250 a 30-day TTL and left the others at 24 h.

Clipping acted only once. The server reports the unclipped gradient norm per step (`unclipped_grad_l2:mean` in the train log). It was 1972 at step 1, so the first update was scaled by $1500/1972 = 0.76$. After step 1 the norm stayed below 1500 (largest 1362).

## Training and accuracy

Accuracy on the fixed eval sets (30 per condition).

| Step | $k=1$ | $k=2$ | $k=3$ | $k=4$ | $k=5$ | $k=6$ | Reverse |
|---|---|---|---|---|---|---|---|
| 0 | 1.00 | 0.37 | 0.13 | 0.03 | 0.03 | 0.00 | 0.53 |
| 50 | 0.70 | 0.93 | 0.87 | 0.70 | 0.27 | 0.10 | 0.90 |
| 100 | 0.73 | 1.00 | 1.00 | 0.73 | 0.07 | 0.00 | 0.70 |
| 150 | 0.13 | 1.00 | 1.00 | 0.93 | 0.07 | 0.00 | 0.57 |
| 200 | 0.03 | 1.00 | 1.00 | 1.00 | 0.00 | 0.00 | 0.27 |
| 250 | 0.27 | 1.00 | 1.00 | 0.97 | 0.00 | 0.00 | 0.17 |

The run reached high accuracy on all three trained $k$ by step 150 and kept it to 250. Batch loss first fell below 1 at step 25. Over steps 151 to 250 it exceeded 0.1 on 5 steps, with a maximum of 0.529 at step 234, and never came near the loss-above-2 exclusion of D-029 after convergence (the only steps above 2 are steps 1 to 11). The median batch loss over steps 201 to 250 is 0.0002, 0.0005 and 0.014 for the $k = 2$, 3 and 4 parts of the batch. No API errors or SDK warnings were logged.

Unlike the earlier mixed runs, this adapter lost the untrained one-hop skills. At step 250 it scores 0.27 on $k = 1$ and 0.17 on reverse, where it answers the forward image in 0.60. The pilot mix of note 10 (data seed 1, no clipping) kept 0.97 and 1.00 at step 150, and the seed-1 mix of note 12 kept 0.97 and 0.93 at step 100.

## Error modes

Method as in note 21, with 200 fresh examples per $k$ from generator seed 24024, scored from the step-250 state through a sampler saved from it. The top wrong letter of each example is sorted by where it sits on the path $f^0(s), f^1(s), \dots$, and examples where $f^{k+1}(s) = s$ are excluded from the error shares (1, 11, 4, 11, 10 and 7 examples for $k = 1$ to 6). Accuracy counts all 200. Intervals are 95% Wilson intervals.

| $k$ | Accuracy | Errors | $f^{k-1}$ | $f^{k+1}$ | Other $f^j$ | Other letter | Most likely letter (cycle $\ge 8$) |
|---|---|---|---|---|---|---|---|
| 1 | 0.165 (0.12 to 0.22) | 167 | 0 | 167 | 0 | 0 | $f^2$ in 132 of 157 |
| 2 | 1.00 (0.98 to 1.00) | 0 | | | | | $f^2$ in 162 of 162 |
| 3 | 1.00 (0.98 to 1.00) | 0 | | | | | $f^3$ in 171 of 171 |
| 4 | 0.975 (0.94 to 0.99) | 4 | 4 | 0 | 0 | 0 | $f^4$ in 168 of 172 |
| 5 | 0.00 (0.00 to 0.02) | 190 | 184 | 0 | 4 | 2 | $f^4$ in 175 of 181 |
| 6 | 0.00 (0.00 to 0.02) | 193 | 0 | 0 | 190 | 3 | $f^4$ in 185 of 193 |

Error columns are counts among the non-excluded examples. The last column uses examples whose cycle through $s$ has at least 8 letters, so that $f^0$ to $f^7$ are all distinct.

![Hop index of the most likely letter for the k = 4 adapter of note 21 and the mixed adapter](../artifacts/mixed_k/error_modes.png)

- **It reads $k$ for trained values.** The answers move with the requested hop count, $f^2$ at $k = 2$, $f^3$ at $k = 3$ and $f^4$ at $k = 4$. The $k = 4$ adapter of note 21 answered $f^4$ at $k = 3$ in 0.98 of the same kind of subset and $f^3$ or $f^4$ at $k = 2$.
- **On $k = 4$ the near miss is one hop short,** as for the $k = 4$ adapter. All 4 non-excluded errors are $f^3$, and the mean probability on $f^3$ is 0.042 against 0.001 on $f^5$.
- **Outside the trained range it clamps.** At $k = 1$ the most likely letter is $f^2$ in 132 of 157 and $f^1$ in 25. At $k = 5$ and $k = 6$ it is $f^4$, with mean probability 0.932 and 0.882. So for $k = 5$ the errors are one hop short and for $k = 6$ two hops short, for the same reason as in note 21. The model goes to the nearest trained count and does not extrapolate. Note 09 saw the same clamp to 2 to 4 on the 30-example eval sets for the AdamW and Dimuon mixed pilots.

## Where the adapter puts its weight

$S$ is the share of the squared $B$ norm (summed over modules, `lm_head` excluded) in layers 6 to 17. $M$ is the share of that looped squared norm in layers 10 to 13 (note 12). Effective rank is the block mean over attention $B$ matrices, as in note 15.

| Adapter | Trained on | Step | $\lVert B \rVert_F$ | $S$ | $M$ | Prelude share | erank prelude | erank loop | erank coda |
|---|---|---|---|---|---|---|---|---|---|
| This run | $k = 2, 3, 4$ | 150 | 1.792 | 0.832 | 0.467 | 0.157 | 3.72 | 4.36 | 2.52 |
| This run | $k = 2, 3, 4$ | 250 | 1.866 | 0.844 | 0.475 | 0.145 | 3.71 | 4.34 | 2.54 |
| Pilot mix, seed 0, data seed 1 | $k = 2, 3, 4$ | 150 | 2.120 | 0.950 | 0.513 | 0.042 | 4.26 | 4.24 | 2.50 |
| Mix, seed 1, data seed 1 | $k = 2, 3, 4$ | 100 | 1.930 | 0.942 | 0.507 | 0.049 | 4.29 | 4.20 | 2.47 |
| `sgd_k2_s0_long` | $k = 2$ | 250 | 1.094 | 0.950 | 0.476 | 0.040 | 4.28 | 4.07 | 2.51 |
| `sgd_k4_s0_long` | $k = 4$ | 150 | 1.913 | 0.960 | 0.603 | 0.031 | 4.39 | 4.50 | 2.53 |
| `sgd_k4_s1_long` | $k = 4$ | 150 | 1.760 | 0.956 | 0.643 | 0.035 | 4.52 | 4.37 | 2.59 |
| `sgd_k4_s1_long` | $k = 4$ | 250 | 1.804 | 0.956 | 0.644 | 0.035 | 4.62 | 4.41 | 2.61 |

"Prelude share" is the share of the total squared $B$ norm in layers 0 to 5. The coda share (layers 18 to 23) is 0.008 to 0.011 in every row.

![Middle share against total B norm](../artifacts/mixed_k/middle_share_vs_norm.png)

Noise references from earlier notes. Between reruns with identical seeds $M$ differed by up to 0.056 and $S$ by up to 0.008 (note 12, D-029). Between LoRA seeds $S$ differed by 0.005 to 0.011 and $M$ by 0.011 to 0.039. Prelude effective rank differed by up to 0.42 between seeds (note 15).

- **$M$ matches $k = 2$, not $k = 4$.** At similar total norm (1.79 to 1.87 against 1.76 to 1.91) the mixed adapter's $M$ is 0.128 to 0.177 below the converged $k = 4$ adapters, more than twice the rerun noise. It is within 0.009 of the $k = 2$ adapter. Against the two earlier mixed runs it is lower by 0.031 to 0.046, which is inside the rerun noise. So learning to take four hops on a third of the batch did not move weight toward the middle of the loop the way training on $k = 4$ alone did.
- **$S$ is lower than in every other adapter in the table.** The gap to the two earlier mixed runs is 0.098 to 0.118, ten times the largest seed or rerun gap in $S$. Per layer, the prelude norms are 0.21 to 0.34 against 0.13 to 0.22 in the pilot mix, and the prelude holds 0.145 to 0.157 of the squared norm against 0.031 to 0.049 elsewhere. Every module type shows it (looped share 0.70 to 0.88 by module at step 150 against 0.91 to 0.97 in the pilot mix).
- **Effective rank.** The loop's effective rank (4.34 to 4.36) lies inside the range of the single-$k$ adapters (4.07 to 4.50). The prelude's (3.71 to 3.72) is 0.54 to 0.91 below every other row, which exceeds the seed gap of 0.42, but this rests on one run.

## What is and is not established

Established for this run.

- A mixed $k = 2, 3, 4$ adapter answers $f^k(s)$ for the requested $k$ within that range on fresh examples (200, 200 and 195 of 200), so it reads $k$ from the prompt. Single-$k$ adapters do not (notes 12 and 21).
- Outside the trained range it answers the nearest trained hop count, $f^2$ for most $k = 1$ prompts and $f^4$ for $k = 5$ and 6.
- Its middle share $M$ is that of the $k = 2$ adapter and well below that of converged $k = 4$ adapters, by more than twice the rerun noise.

Not established.

- **Why $S$ is low.** This run differs from the earlier mixed runs in data seed and in clipping. Clipping changed only the size of the step-1 update (factor 0.76), so it does not obviously redistribute weight across layers, but no run separates the two. The low $S$ could also be a rare outcome of training noise. The loss of $k = 1$ and reverse accuracy and the extra prelude weight appear together here, and one run cannot say whether they are linked. A second LoRA seed or data seed, and a step-1 export, would separate these.
- **Whether the $M$ result holds in general.** One run, though the two earlier mixed runs agree with it on $M$ (0.507 and 0.513, also near the $k = 2$ value).
- **How the model reads $k$.** This probe reads only the output distribution. It does not show where in the network the hop count is decoded.
- **Training noise on the error modes.** One state, one example seed. The 30-example eval sets put $k = 4$ at 0.93 to 1.00 over steps 150 to 250, so the state at another step could differ slightly.

## Files

- `scripts/24_mixed_k.py` (`train`, `sample`, `analyze`, each resumable). It reuses the error-mode code of `scripts/23_error_modes.py`, the $S$ and $M$ code of `scripts/15_single_condition_long.py` and the effective-rank code of `scripts/17_adapter_conditioning.py`.
- `artifacts/mixed_k/mixk_s0_d24/` holds the train log, eval rows and adapter stats at steps 150 and 250. No adapter weights are kept.
- `artifacts/mixed_k/error_modes/` holds the examples, raw sampler outputs and per-example classifications.
- Saved states with a 30-day TTL (from 2026-11-30): `tinker://b352c036-5eaa-5940-9463-a7b09ce7cb8a:train:0/weights/mixk_s0_d24-s150` and `tinker://b352c036-5eaa-5940-9463-a7b09ce7cb8a:train:0/weights/mixk_s0_d24-s250`. Sampler weights of the step-250 state are at the path in `artifacts/mixed_k/error_modes/sampler_path.json`, also with a 30-day TTL.

# 24. Data seed 24's first batch is the outlier, and four of its examples carry most of the excess

Data seed 24's first batch is the unusual one, not data seed 1's. Over 22 further first batches (mixed $k = 2, 3, 4$ for data seeds 1 to 11, and $k = 4$ only for the same seeds), the first update has looped share $S$ between 0.939 and 0.950 and puts 0.042 to 0.055 of its squared norm in layers 0 to 5. Data seed 24's first mixed batch gives $S = 0.689$ and 0.707 in two runs. Its looped part is of normal size, and the drop in $S$ comes from extra gradient in layers 0 to 5, mostly in attention. Bisecting the batch shows that four $k = 3$ examples (positions 12 to 15) have a layers-0-to-5 gradient norm of at least 953, against 1143 for the whole batch and 250 to 466 for other whole batches. No batch-level descriptor sets the batch apart. Code is in `scripts/26_first_batch_share.py`, numbers in `artifacts/first_batch_share/tables.json`.

## Setup

Each measurement is one SGD-mode update from a fresh rank-8 LoRA client with LoRA seed 0, so every run starts from the same $A$ and from $B = 0$. The optimizer is AdamW with learning rate 2.9 and $\epsilon = 10^4$, so the effective rate is $\eta_{\text{eff}} = 2.9 \times 10^{-4}$, with no clipping and no weight decay. These are note 23's settings. The batch is the first batch (step index 0) of the harness for that data seed, 32 examples. A mixed batch holds 11 examples of $k = 2$ (positions 0 to 10), 11 of $k = 3$ (11 to 21) and 10 of $k = 4$ (22 to 31). After the update the adapter was exported, its per-layer and per-module norms computed, and the 371 MB file deleted.

The model has 24 layers, and layers 6 to 17 run three times with shared weights (note 01). $S$ is the share of the squared Frobenius norm of $B$ (summed over modules of layers 0 to 23, `lm_head` excluded) in layers 6 to 17, and the prelude share is the share in layers 0 to 5. Layers 18 to 23 hold the rest, 0.004 to 0.010 in the whole-batch exports. $M$ is the share of the looped squared norm in layers 10 to 13 (note 12). In SGD mode the first update is linear in the gradient, $\Delta B = -\eta_{\text{eff}}\, g_B$ (note 10), so a norm of $\Delta B$ divided by $\eta_{\text{eff}}$ is the norm of the gradient over the same tensors. The training loss is a sum over examples (Tinker reports `loss:sum`), so the gradient of a batch is the sum of the gradients of its parts. Halving a batch roughly halves the gradient norm (below), which fits a sum rather than a mean. "Prelude gradient norm" below is $\lVert \Delta B_{0..5} \rVert_F / \eta_{\text{eff}}$, and likewise for the loop.

New exports are mixed batches of data seeds 2 to 11, a repeat of data seed 24, $k = 4$ batches of data seeds 2 to 11, and three parts of data seed 24's batch. The step-1 exports of note 23 (mixed, data seeds 1 and 24) and note 12 ($k = 4$, data seed 1) have the same settings and are reused. The untuned model's top-20 log-probabilities at the answer position were scored for every example of every first batch (736 examples) with the deterministic sampler (note 16).

## How $S$ varies across first batches

| First batch | Batches | $S$ | Prelude share | $M$ | Gradient norm | Prelude gradient norm | Loop gradient norm |
|---|---|---|---|---|---|---|---|
| Mixed, data seeds 1 to 11 | 11 | 0.940 to 0.950 | 0.042 to 0.055 | 0.467 to 0.481 | 1218 to 2044 | 250 to 466 | 1187 to 1984 |
| $k = 4$, data seeds 1 to 11 | 11 | 0.939 to 0.949 | 0.046 to 0.053 | 0.463 to 0.478 | 1347 to 1806 | 301 to 395 | 1306 to 1754 |
| Mixed, data seed 24, first run (note 23) | 1 | 0.689 | 0.307 | 0.358 | 2065 | 1143 | 1714 |
| Mixed, data seed 24, repeat | 1 | 0.707 | 0.289 | 0.368 | 2014 | 1082 | 1694 |

![Looped share of the first update for each first batch](../artifacts/first_batch_share/share_by_batch.png)

- **Data seed 24 is the outlier.** It sits 0.23 to 0.25 below the lowest of the other 22 batches, whose full range is 0.011. Data seed 1's mixed batch ($S = 0.942$) is in the middle of that range.
- **The effect repeats.** The two data-seed-24 runs differ by 0.018 in $S$, and their per-layer profiles have cosine 0.999. That gap is small against the 0.23 to 0.25 gap to the other batches. Identical calls give gradients that differ by 7.9% in relative norm (note 17), so some difference between the two runs is expected.
- **The mixed and $k = 4$ batches agree.** For the same data seed their $S$ differ by at most 0.008, and the two ranges overlap. Some pairs share examples (8 or 9 of the $k = 4$ part for data seeds 2, 7, 8, 9 and 10, and 4 for data seed 5), so the two groups are not fully independent.
- **How often.** One low batch in 23 gives a rate whose exact 95% interval is 0.001 to 0.22. Data seed 24 was included because it had already shown a low $S$, so this count is biased upward.

## Where the extra weight sits

The loop gradient of data seed 24 (1714 and 1694) lies inside the range of the other batches. Its prelude gradient (1143 and 1082) is 2.3 to 4.6 times theirs. So the lower $S$ comes from weight added in layers 0 to 5, not from weight lost in the loop.

![Per-layer share of squared B norm after the first update](../artifacts/first_batch_share/layer_share.png)

Against the mean profile of the other 22 batches, data seed 24's first run has 9.7, 7.9, 14.3 and 5.0 times the share in layers 0 to 3, 2.6 and 5.5 times in layers 4 and 5, and 2.4 times in layer 6. Layers 8 to 23 have 0.5 to 0.7 times the usual share, which is what the larger prelude does to the denominator.

Attention takes more of the excess than the MLP experts. The prelude share is $\lVert \Delta B_{0..5} \rVert_F^2 / \lVert \Delta B_{0..23} \rVert_F^2$ computed within one module group, and it is 0.341 for attention and 0.229 for experts, against at most 0.059 and 0.049 for the other batches. Attention modules hold 0.77 of the layers-0-to-5 squared norm for data seed 24, against 0.61 to 0.65 for the other batches. By module, the fractions of the layers-0-to-5 squared norm show the largest relative rise for the query adapter `attn.wq_du` (0.107 against a mean of 0.036 elsewhere) and the key adapter `attn.wk_dv` (0.056 against 0.029). The output and value adapters keep about their usual fractions (0.290 against 0.266, and 0.225 against 0.231). Since the whole prelude grew, they still carry a large part of the absolute excess. The expert adapters lose fraction, `mlp.experts.w1` 0.116 against 0.180 and `w3` 0.092 against 0.153. Fractions were not split by layer within 0 to 5.

## Which examples

Batch-level descriptors give no lead. Across the 12 mixed batches, data seed 24's batch is inside the range of the other 11 on every descriptor measured. These are mean untuned loss (4.385 against 3.303 to 4.985), largest example loss, the largest example's and top three's share of the batch loss, untuned accuracy, share answered with the one-hop letter, share answered off the path, number of distinct answers and per-condition losses. Every prompt is 174 tokens. With one outlier among 12 batches a rank correlation cannot say anything, so none is reported for the mixed group.

Bisection with three more exports narrowed the excess to four examples. The step-1 gradient is a sum over examples, so for any part of the gradient the triangle inequality gives $\lVert g_{12..15} \rVert \ge \lVert g_{0..15} \rVert - \lVert g_{0..7} \rVert - \lVert g_{8..11} \rVert$.

| Examples of data seed 24's batch | $S$ | Prelude share | Gradient norm | Prelude gradient norm | Loop gradient norm |
|---|---|---|---|---|---|
| 0 to 15 | 0.545 | 0.453 | 1628 | 1096 | 1202 |
| 0 to 7 | 0.943 | 0.049 | 498 | 110 | 484 |
| 8 to 11 | 0.919 | 0.051 | 147 | 33 | 141 |
| 12 to 15, lower bound | | | 982 | 953 | 577 |

Examples 0 to 7 and 8 to 11 have ordinary profiles. So examples 12 to 15 carry a prelude gradient of norm at least 953, against 1143 for the whole batch (a separate export) and 250 to 466 for ordinary whole batches. Examples 16 to 31 were not exported on their own, so their contribution is known only indirectly, as the whole batch's prelude gradient is just 4% above that of examples 0 to 15. Each comparison of norms is subject to the gradient noise of note 17 (11.1% in layers 0 to 5), which is small against these gaps. The four examples are $k = 3$ with paths `iqeb`, `xsza`, `ncxj` and `rjmp`. Their untuned losses are 0.82, 6.65, 4.63 and 10.01, at percentiles 0.04, 0.83, 0.49 and 0.99 of the 736 first-batch examples. `ncxj` and `rjmp` have tables with 4 fixed points ($f(x) = x$), which only 9 of the 736 examples have, but seven other batches with normal $S$ also contain one. The export budget ran out here, so which of the four (or which combination) drives the excess, and why, is not measured.

## Consequences for earlier claims

Every earlier training run in `artifacts/` used data seed 1, apart from one collapse replay with data seed 2 and the two data-seed-24 runs of notes 22 and 23. The claims that rest on $S$ or $M$ from data seed 1 are these.

1. Note 10's looped share of 0.95 for SGD mode, and note 12's replication with LoRA seed 1 (0.942 against 0.950).
2. Note 12's main-form H3 result. The $k = 4$ minus $k = 2$ gap in $S$ was +0.0008 and −0.0052 against a LoRA-seed spread of 0.005 to 0.011. At step 1, the spread over 22 ordinary first batches (0.011) is the same size as that LoRA-seed spread, so this test finds no larger noise floor than note 12 assumed and the null result stands. It does not test the spread at convergence.
3. Note 12's weak form. The $k = 4$ minus $k = 2$ gap in $M$ was +0.075 to +0.088 at step 100 and +0.128 to +0.168 at convergence. At step 1, $M$ spans 0.463 to 0.481 over the 22 ordinary batches, a range of 0.017. The gap grows during training, so the step-1 spread is not its noise, and the spread of converged $M$ across data seeds stays unmeasured.
4. Note 22's comparison of the mixed run's $M$ (0.467 at step 150) with the $k = 2$ adapter (0.476) and the $k = 4$ adapters. That run used data seed 24, whose first update has $M = 0.358$ and 0.368, more than 0.09 below every ordinary batch. In note 23's runs at step 150, the data-seed-24 run without clipping has $M = 0.534$ and the data-seed-1 mixed run with clipping 0.546 (`artifacts/mixed_k_share/compare.json`). So the claim that a mixed adapter has the $M$ of a $k = 2$ adapter rests on the outlier batch and on one run, and it should be treated as unestablished.
5. The adapters of notes 09 and 11 ($S$ of 0.45 to 0.51 and 0.60) used AdamW or Dimuon at ordinary $\epsilon$, which are not linear in the gradient. Their first-batch sensitivity was not tested here.

One outlier batch in 23 moved step-1 $S$ by about 0.25 and $M$ by about 0.11, and note 23 found that such a step-1 profile persists to step 150. A single run therefore has some chance (0.001 to 0.22 by the interval above) of starting from such a batch, and comparisons of single runs inherit that risk.

## What is and is not established

Established for LoRA seed 0 and this SGD-mode step.

- First-update $S$ is narrow across first batches (0.939 to 0.950 over 22), for both mixed and $k = 4$ batches, and data seed 1's batch is typical.
- Data seed 24's first batch is reproducibly low (0.689 and 0.707), because of extra gradient in layers 0 to 5, mostly attention queries and keys in layers 0 to 3, while its loop gradient is of normal size.
- Four examples (positions 12 to 15) have a prelude gradient norm of at least 953, two to four times that of an ordinary batch of 32.

Not established.

- Which of the four examples drives it, and what property of an example produces a large gradient in the first layers. Fixed points in the table are a candidate with weak support.
- The rate of such batches, beyond the interval 0.001 to 0.22.
- Whether other LoRA seeds, ranks or optimizers react to the same batch the same way.

## Files

- `scripts/26_first_batch_share.py` with subcommands `collect`, `topk`, `subset` and `analyze`.
- `artifacts/first_batch_share/tables.json` holds every number above. `artifacts/first_batch_share/step1/` holds one file per new export with per-(layer, module) norms, per-example training losses and timings. `artifacts/first_batch_share/topk.json` holds the untuned top-20 scoring. The two figures are `share_by_batch.png` and `layer_share.png`. No weights are kept.

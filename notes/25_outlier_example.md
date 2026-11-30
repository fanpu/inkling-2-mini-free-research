# 25. One example carries the outlier batch, and its large gradient needs the table's fixed points

Example 15 of data seed 24's first mixed batch (path $r \to j \to m \to p$, $k = 3$) carries the whole excess in layers 0 to 5. Alone, its first-update gradient has norm 1430, with 1065 in layers 0 to 5, against 1143 in layers 0 to 5 for the full batch of 32 and 4 to 33 for every other single example measured. Swapping the images of its four fixed points in pairs leaves the loss at 9.96 (from 10.01) and the untuned model's top answer unchanged, and cuts the gradient to 87 and the layers-0-to-5 part to 21. A large loss is not enough. The two highest-loss examples among the 736 first-batch examples (losses 12.53 and 11.64) have ordinary gradients (137 and 114). Reordering the table lines of example 15 also removes the effect, but it changes the untuned answer and halves the loss, so that edit does not separate layout from loss. What about the fixed points, in this table and line order, produces the large gradient is not established. Code is in `scripts/27_outlier_example.py`, numbers in `artifacts/outlier_example/tables.json`.

## Setup

Every readout uses note 24's procedure. A fresh rank-8 LoRA client with LoRA seed 0 (so the same $A$ and $B = 0$ every time) takes one forward-backward pass and one AdamW step with learning rate 2.9 and $\epsilon = 10^4$, which acts as SGD at effective rate $\eta_{\text{eff}} = 2.9 \times 10^{-4}$ (note 10). The adapter is then exported, its per-(layer, module) norms computed, and the 371 MB file deleted. A readout here uses one example instead of a batch. In this mode $\Delta B = -\eta_{\text{eff}}\, g_B$, so a "gradient norm" below is $\lVert \Delta B \rVert_F / \eta_{\text{eff}}$ over the stated layers, with `lm_head` excluded. "Prelude" means layers 0 to 5, "loop" layers 6 to 17 and "coda" layers 18 to 23.

On normalisation, Tinker's cross-entropy loss is a sum over the supervised tokens and every example has one (`loss:sum` in each record equals the example's loss). So a batch gradient is the sum of its examples' gradients with no division by batch size, and a single-example norm compares directly with a batch norm. The sum of the four single-example prelude norms of examples 12 to 15 is 1108. By the triangle inequality this is an upper bound on the prelude norm of their sum, and note 24's bisection gave a lower bound of 953, so the two are consistent.

Untuned answer distributions come from the deterministic sampler (note 16), top 20 log-probabilities at the answer position for all 736 examples of the 23 first batches of note 24 and for the two edited prompts. The sampler's loss equals the training forward loss on every example read out here. Letter probabilities count the spaced and the bare token, as in note 21.

## Results

The eight readouts, one example each.

| Example | Path | Untuned loss | Loss percentile of 736 | Untuned top letter, probability | Fixed points | Gradient norm | Prelude | Loop | Coda | $S$ | Prelude share |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Seed 24, example 12 | i q e b | 0.82 | 0.04 | b ($f^3$), 0.44 | 0 | 24 | 4 | 23 | 4 | 0.946 | 0.027 |
| Seed 24, example 13 | x s z a | 6.65 | 0.83 | s ($f^1$), 0.38 | 1 | 53 | 9 | 48 | 20 | 0.818 | 0.031 |
| Seed 24, example 14 | n c x j | 4.63 | 0.50 | x ($f^2$), 0.78 | 4 | 148 | 30 | 144 | 17 | 0.945 | 0.042 |
| **Seed 24, example 15** | **r j m p** | **10.01** | **0.99** | **j ($f^1$), 0.66** | **4** | **1430** | **1065** | **953** | **30** | **0.445** | **0.555** |
| Example 15, fixed points removed | r j m p | 9.96 | 0.99 | j ($f^1$), 0.84 | 0 | 87 | 21 | 80 | 27 | 0.843 | 0.060 |
| Example 15, lines reordered | r j m p | 4.68 | 0.50 | m ($f^2$), 0.84 | 4 | 155 | 33 | 150 | 18 | 0.942 | 0.044 |
| Seed 2 mixed, example 19 | v e o y | 12.53 | 1.00 | e ($f^1$), 0.86 | 1 | 137 | 27 | 131 | 30 | 0.913 | 0.040 |
| Seed 8 $k = 4$, example 0 | d x v y l | 11.64 | 1.00 | v ($f^2$), 0.93 | 2 | 114 | 20 | 107 | 35 | 0.874 | 0.031 |

For comparison, ordinary whole batches of 32 have gradient norm 1218 to 2044 and prelude norm 250 to 466 (note 24). Data seed 24's whole batch has a prelude norm of 1143 and 1082 in two runs. Example 15 alone matches it, and its total norm (1430) is that of a whole ordinary batch.

![Per-layer gradient norm of single examples](../artifacts/outlier_example/layer_grad_norm.png)

### Example 15 alone reproduces the batch's profile

Its prelude share is 0.555, and attention holds 0.78 of its prelude squared norm, against 0.62 to 0.67 for the other seven examples. Within the prelude, the query adapter `attn.wq_du` holds 0.113 and the key adapter `attn.wk_dv` 0.058, against 0.035 to 0.051 and 0.024 to 0.032 for the others. These are the same modules that rose in note 24's whole-batch export (0.107 and 0.056). Its middle share $M$ (layers 10 to 13 within the loop) is 0.113, against 0.402 to 0.462 for the others, which explains the batch's low $M$ in note 24.

The per-layer profile shows where the extra gradient appears. In the coda example 15 is ordinary (coda norm 30 against 4 to 35). The excess starts inside the loop and grows toward the input, from 40 at layer 17 to 686 at layer 6, then stays between 310 and 511 in layers 0 to 5. The other examples have their largest gradient in the middle of the loop and at most 17 in any of layers 0 to 5.

Its gradient also points elsewhere. Over the attention $B$ matrices of the prelude, the cosine between any two of the other six examples with norm above 50 is 0.42 to 0.71. Example 15's cosine with each of the other seven is between $-0.08$ and $0.04$, including its own edited versions. So example 15 adds a new direction to the batch gradient, not a larger copy of the usual one.

### Loss does not explain it

The gradient of the cross-entropy loss with respect to the logits is $p - e_y$, where $p$ is the predicted distribution and $e_y$ the one-hot answer, and $\lVert p - e_y \rVert^2 = \sum_i p_i^2 - 2p_y + 1 \le 2$ whatever the loss. A confidently wrong answer therefore cannot make the output gradient more than about $\sqrt 2$ in norm, and any large difference between examples must come from the backward pass through the network.

The data agree. Nine of the 736 first-batch examples have a higher untuned loss than example 15. The two highest (12.53 and 11.64), both answered confidently with an earlier hop ($f^1$ at 0.86 and $f^2$ at 0.93), have gradient norms of 137 and 114 and prelude shares of 0.040 and 0.031. Example 15's untuned answer ($f^1 = j$ at 0.66) is the most common error mode at $k = 3$ (66 of the 132 $k = 3$ first-batch examples have $f^1$ as top letter). The fixed-point edit is the cleanest test. It keeps the loss (9.96 against 10.01) and the top answer ($j$), and the gradient drops from 1430 to 87.

### What the prompt looks like

Every prompt in the 23 batches renders to 173 tokens with the prefill, from the same template, so length and rare tokens are not candidates. Example 15's table maps $c$, $f$, $k$ and $v$ to themselves. Only 9 of the 736 examples have four or more fixed points (7 with four, 2 with five), and example 14 of the same batch is one of them with an ordinary gradient (148). Example 15's start letter $r$ sits on line 18 of the shuffled table, between the fixed-point lines `k -> k` (line 17) and `v -> v` (line 19), and the line of its first hop ($j$, line 22) is next to `f -> f` (line 23). Three of the 736 examples have the start line between two fixed-point lines. The other two (data seed 9 $k = 4$, example 14, and data seed 11 mixed, example 12) sit in batches with ordinary $S$, which suggests, without a single-example readout, that this arrangement is not sufficient either. Its path does not revisit a letter, the start differs from the answer, and the cycle through $r$ has 19 letters.

Removing the fixed points was done by swapping images in pairs ($c \to f$, $f \to c$, $k \to v$, $v \to k$), which changes 4 of 26 table lines and leaves the path, the start and the line order alone. Reordering the lines keeps the function and the four fixed points but moves every line. Both edits remove the effect. The reorder also moves the untuned answer from $f^1$ to $f^2$ and the loss from 10.01 to 4.68, so it shows that the fixed points alone, in another layout, do not produce a large gradient, and it cannot say whether layout matters at fixed loss.

## What is and is not established

Established, for LoRA seed 0 and this SGD-mode first step.

- Example 15 of data seed 24's first batch is the outlier. Its single-example gradient (1430, prelude 1065) is 9 to 60 times that of the other seven examples read out and as large as an ordinary whole batch. It accounts for the batch's prelude excess, its low $M$ and its query and key loading. These gaps are far above the 8% replay noise (11% in layers 0 to 5) of note 17.
- High untuned loss is not sufficient. Two examples with higher loss and more confident wrong answers have ordinary gradients.
- In this example the fixed points are necessary. Removing them at unchanged loss and unchanged answer cuts the gradient by a factor of 16 and the prelude gradient by a factor of 50.
- The large gradient enters the backward pass inside the loop and grows toward the input. The coda gradient is ordinary.

Not established.

- Why these fixed points matter. Four fixed points also occur in example 14 with an ordinary gradient, and the same four in a different line order gave an ordinary gradient. Each of the 8 readouts is one run, and the edits test one example.
- Whether the effect needs a specific arrangement of lines (for example the start line between two fixed-point lines) or is set by the activations of this one prompt. Testing that needs readouts of prompts built to have the arrangement, and of reorderings that keep the loss.
- How rare such examples are. One of the 736 first-batch examples is known to be one. The other 735 were read only as parts of batches.
- Whether it depends on the LoRA seed, since $A$ fixes which directions of the weight gradient the readout sees.

## Files

- `scripts/27_outlier_example.py` with subcommands `topk`, `readout` and `analyze`. The edits are `edit_fixed_points` and `edit_shuffle_lines`.
- `artifacts/outlier_example/readout/` holds one record per readout with per-(layer, module) norms, the example, its training loss, the forward-backward metrics and timings. No weights are kept. The prelude and loop attention $B$ matrices used for the cosines were kept outside the repository and the cosines are in `tables.json`.
- `artifacts/outlier_example/topk20.json` holds the untuned top 20 for 738 prompts. `tables.json` holds every number above, and `layer_grad_norm.png` is the figure.

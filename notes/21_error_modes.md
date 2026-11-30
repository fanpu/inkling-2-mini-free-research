# 21. Error modes by hop count

"One hop short" is not the general error mode. It is what a model with a fixed hop count produces when asked for one hop more than that count. The untuned model mostly stops after one or two hops. Among its errors the top wrong letter is $f^{k-1}(s)$ in 0.91 at $k = 2$ and 0.42 at $k = 3$, then 0.05 or less from $k = 4$ on, where it prefers $f^1$ or $f^2$. The regenerated $k = 4$ adapter answers $f^4(s)$ for every $k \ge 3$, and $f^3$ or $f^4$ for $k = 1$ and 2. So its errors at $k = 5$ are all one hop short (286 of 286), at $k = 3$ all one hop too many (282 of 282), and at $k = 6$ all two hops short (284 of 284). On its own task it is right on 299 of 300, and its runner-up letter is $f^3$ in 0.81 of examples, which matches note 19 on fresh data. A uniform guess over the 25 wrong letters would make $f^{k-1}$ and $f^{k+1}$ each $1/25 = 0.04$ of errors. Code is in `scripts/23_error_modes.py`, outputs in `artifacts/error_modes/`, numbers in `artifacts/error_modes/tables.json`.

## Question

In the pointer-chasing task (note 06) the prompt lists a random permutation $f$ of the 26 letters as a table, names a start letter $s$ and a hop count $k$, and the answer is $f^k(s)$. Note 19 found that the late loss spikes of a $k = 4$ adapter come from rare examples answered with $f^3(s)$, one hop short. Inkling 2 Mini runs layers 6 to 17 three times with shared weights (note 01). If each of those 3 passes did about one hop, one hop short might be the typical failure. Is it, and how does the mix of wrong answers depend on $k$ and on training?

## Method

1. 300 fresh examples for each $k \in \{1, \dots, 6\}$ from `task_pointer.generate` with seed 23023. This is neither the eval seed 2026 nor any training seed of data seed 1 ($10^6 + \text{step}$). Answers are balanced over the alphabet and the path $f^0(s), \dots, f^k(s)$ never repeats a letter, as in note 06.
2. Two models. The base model with no adapter ("untuned"), and the rank-8 LoRA state `det_regen_s150-s150` ("trained"). The trained state is a rerun of note 14's seed-0 $k = 4$ run to step 150 (note 17), trained only on $k = 4$ with data seed 1 and AdamW at $\epsilon = 10^4$, which acts as SGD with momentum (note 10). The trained weights were saved once for sampling. Before use they reproduced note 19's answer log-probability on the step-185 example ($-8.627176284790039$) bit for bit (`regen_check.json`).
3. One sampler request per example, scored as in note 19 and `train_lib.score`. The model's reply is prefilled with "Answer:" so the next token is the answer letter (note 06). The request sends that prompt plus the correct answer token, so the request returns the exact log-probability of the answer and the top 20 tokens at the answer position. 3600 requests, 8 in flight, about 100 s per 300, no failed attempts.
4. Letter probabilities come from the top 20. Both the spaced token ` x` and the bare token `x` count as letter x (the bare forms carried at most 0.0013 of mass on average). Mass outside the top 20 averaged at most 0.064 per example (untuned, $k = 6$) and at most 0.0003 for the trained model.
5. The **top wrong letter** of an example is its most probable letter other than the answer. It is sorted into $f^{k-1}$, $f^{k+1}$, another $f^j$ with $0 \le j \le k-2$, or another letter. The table is a permutation, so all 26 letters appear in it, and under a uniform guess over the 25 wrong letters these categories have chance $1/25$, $1/25$, $(k-1)/25$ and $(24-k)/25$.
6. **Coinciding iterates.** The generator keeps $f^0, \dots, f^k$ distinct, so the only possible clash among $f^0, \dots, f^{k+1}$ is $f^{k+1}(s) = s$, when the cycle through $s$ has length $k+1$. These examples (8, 16, 13, 11, 14 and 16 for $k = 1$ to 6) are excluded from the error-mode table. The figure uses the hop index $j$ of the model's most likely letter, and it keeps only examples whose cycle through $s$ has at least 8 letters, so that $f^0, \dots, f^7$ are all distinct (224 to 284 examples per row).

Accuracy counts the greedy token, as in the harness. Errors are classified by the top wrong letter, which is the greedy token whenever the greedy token is a letter. For the untuned model at $k = 4$ to 6 the greedy token is not a letter in 24, 27 and 49 of 300 examples (`n_greedy_not_letter`). Intervals are 95% Wilson intervals.

## Results

### Error modes

Shares are among the errors of non-excluded examples, with 95% intervals.

| Model | $k$ | Accuracy | Errors | $f^{k-1}$ | $f^{k+1}$ | Other $f^j$ | Other letter |
|---|---|---|---|---|---|---|---|
| Untuned | 1 | 0.99 (0.97 to 1.00) | 3 | 0 | 3 | 0 | 0 |
| Untuned | 2 | 0.35 (0.30 to 0.41) | 185 | 0.91 (0.86 to 0.95) | 0.02 (0.01 to 0.05) | 0.00 (0.00 to 0.02) | 0.07 (0.04 to 0.12) |
| Untuned | 3 | 0.02 (0.01 to 0.04) | 281 | 0.42 (0.37 to 0.48) | 0.00 (0.00 to 0.02) | 0.45 (0.39 to 0.51) | 0.12 (0.09 to 0.17) |
| Untuned | 4 | 0.01 (0.01 to 0.03) | 285 | 0.05 (0.03 to 0.09) | 0.01 (0.01 to 0.04) | 0.76 (0.71 to 0.81) | 0.17 (0.13 to 0.22) |
| Untuned | 5 | 0.01 (0.00 to 0.02) | 284 | 0.01 (0.00 to 0.03) | 0.00 (0.00 to 0.01) | 0.80 (0.75 to 0.84) | 0.19 (0.15 to 0.24) |
| Untuned | 6 | 0.02 (0.01 to 0.04) | 279 | 0.01 (0.01 to 0.04) | 0.02 (0.01 to 0.04) | 0.71 (0.66 to 0.76) | 0.25 (0.21 to 0.31) |
| Trained | 1 | 0.02 (0.01 to 0.05) | 292 | 0.04 (0.03 to 0.07) | 0.13 (0.10 to 0.17) | 0.00 (0.00 to 0.01) | 0.83 (0.78 to 0.86) |
| Trained | 2 | 0.00 (0.00 to 0.01) | 284 | 0.00 (0.00 to 0.01) | 0.17 (0.13 to 0.22) | 0.04 (0.02 to 0.06) | 0.79 (0.74 to 0.84) |
| Trained | 3 | 0.02 (0.01 to 0.04) | 282 | 0.00 (0.00 to 0.01) | 1.00 (0.99 to 1.00) | 0.00 (0.00 to 0.01) | 0.00 (0.00 to 0.01) |
| Trained | 4 | 1.00 (0.98 to 1.00) | 1 | 1 | 0 | 0 | 0 |
| Trained | 5 | 0.00 (0.00 to 0.01) | 286 | 1.00 (0.99 to 1.00) | 0.00 (0.00 to 0.01) | 0.00 (0.00 to 0.01) | 0.00 (0.00 to 0.01) |
| Trained | 6 | 0.00 (0.00 to 0.01) | 284 | 0.00 (0.00 to 0.01) | 0.00 (0.00 to 0.01) | 1.00 (0.99 to 1.00) | 0.00 (0.00 to 0.01) |
| Chance | $k$ | | | 0.04 | 0.04 | $(k-1)/25$ | $(24-k)/25$ |

Rows with 1 or 3 errors are given as counts. Accuracy is over all 300 examples, including the excluded ones.

The "other letter" column for the trained model is not random. At $k = 1$ it is mostly $f^3$ and at $k = 2$ mostly $f^4$, both beyond $f^{k+1}$, as the figure shows. Two small cells are the same answers under another name. At $k = 1$ the 13 $f^{k-1}$ errors all have a cycle of length 3 through $s$, so $f^3 = f^0$. At $k = 2$ the 10 "other $f^j$" errors all have a cycle of length 4, so $f^4 = f^0$.

![Hop index of the most likely letter for each k, untuned and trained](../artifacts/error_modes/error_modes.png)

### The untuned model mostly stops after one or two hops

From $k = 3$ on, the untuned model's most likely letter is $f^1$ or $f^2$ in 0.62 to 0.84 of examples (cycle-length-8 subset, `top_letter_j_cycle_ge_8`). One hop short is the leading error only at $k = 2$, where $f^{k-1}$ is $f^1$, and it is tied with $f^1$ at $k = 3$ (119 against 126 errors). At $k = 4$ to 6 the mean probability on $f^{k-1}$ is 0.019 to 0.045 and on $f^2$ 0.15 to 0.25 (`mean_mass_fj_clean`). Its uncertainty also spreads. Mass on letters off the path grows from 0.08 at $k = 2$ to 0.34 at $k = 6$, and at $k = 6$ the greedy token is not a letter in 49 of 300 examples.

This repeats note 06 on new examples (note 06 had 0.35 and 0.10 at $k = 2$ and 3 on 60 examples, here 0.35 and 0.02 on 300).

### The trained model takes four hops from k = 3 on

At $k \ge 3$ the trained model's most likely letter is $f^4$ in 0.98 to 1.00 of the cycle-length-8 subset, and its mean probability on $f^4$ is 0.973 to 0.993. So its errors fall into whichever category $f^4$ belongs to. That is $f^{k+1}$ at $k = 3$, $f^{k-1}$ at $k = 5$ and $f^{k-2}$ at $k = 6$. At $k = 2$ it answers $f^4$ in 0.83 and $f^3$ in 0.17. At $k = 1$ it answers $f^3$ in 0.88 and $f^2$ in 0.12 (28 of 224), and never $f^4$. Its answer mass is concentrated (letters off the path carry at most 0.001 from $k = 3$ on).

This extends note 12's finding that an adapter trained on a single $k$ learns a fixed hop count. The $k = 2$ adapter there took two hops on $k = 3$ and $k = 4$ prompts. The $k = 4$ state here takes four hops on $k = 3$, 5 and 6, and three or four on $k = 1$ and 2.

### On its own task, the near miss is one hop short

At $k = 4$ the trained model is wrong on 1 of 300, and that error is $f^3$. Over the 289 non-excluded examples, the strongest wrong letter is $f^3$ in 233 (0.81, interval 0.76 to 0.85), $f^5$ in 25 (0.09), other path letters in 4 and other letters in 27. The mean probability on $f^3$ is 0.009, against 0.001 on $f^5$. Note 19 saw $f^3$ as the strongest wrong letter in all 32 of the highest-loss training examples. On fresh examples the same preference holds for the typical example, not only the hard ones.

## What this says about one hop per pass

A strict reading, where each of the 3 passes performs one hop, would cap the model at about three hops. The trained state reliably takes four, on $k = 4$ and on $k = 5$ and 6 alike, so at least one hop happens outside that picture, in the layers that are not looped (0 to 5 and 18 to 23) or as more than one hop in some pass. This output-level probe does not locate where hops happen. They only show that hop count at the output is learned and fixed, and that its link to the 3 passes is not one to one.

## What is and is not established

Established, for these two models on these 1800 examples.

- The untuned model's most likely letter is $f^1$ or $f^2$ in 0.62 to 0.84 of examples for $k \ge 3$. One hop short leads only at $k = 2$ (0.91 of errors) and is about tied with $f^1$ at $k = 3$.
- The $k = 4$ state answers $f^4$ for $k \ge 3$, so its error category is set by where $f^4$ sits relative to $k$, not by a tendency to stop one hop early.
- On $k = 4$, the trained model's runner-up letter is $f^3$ in 0.81 of examples, far above the chance of 0.04.
- The excluded examples where $f^{k+1}(s) = s$ are 2.7 to 5.3% of each $k$, so adding them back could move any share in the table by at most $16/300 = 0.053$. For the trained model they fit the same pattern, for example all 13 excluded $k = 3$ examples answer $f^4$, which there equals $s$ (`errors_all_top_wrong_j`).

Not established.

- **Other states and seeds.** One trained state (one LoRA seed, one data seed, one run, step 150) and one example seed. Note 12 has a $k = 2$ adapter behaving the same way, but other $k = 4$ seeds and states from other training stages were not probed. The $k = 1$ behaviour (three hops, not four) in particular may not hold elsewhere.
- **Mixed-$k$ adapters.** Notes 09 and 10 trained on $k \in \{2, 3, 4\}$. Their error modes were not measured here.
- **Where the hops happen inside the model.** This probe reads only the output distribution.
- **Exact masses for letters outside the top 20.** These are counted as zero. The unresolved mass is small for the trained model (at most 0.004 in any example) and up to 0.14 in one untuned $k = 6$ example.

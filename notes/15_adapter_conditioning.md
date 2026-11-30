# 15. Conditioning of the LoRA $B$ matrices, looped against unlooped layers

The attention $B$ matrices of the looped layers are not closer to rank one than those of the unlooped layers. The coda (layers 18 to 23) is the most rank-one block in every run, with an effective rank near 2.5 out of 8 against about 4.2 for the loop and 4.3 for the prelude. The loop is usually a little closer to rank one than the prelude, but by at most about 0.5, which is close to the seed gap of 0.3. The one clear change is at the late collapse of `sgd_k4_s0_long`. Between steps 150 and 200 the loop's mean effective rank fell from 4.50 to 3.86, while six replays from the same step-150 state, including two that also blew up, ended between 4.51 and 4.64. Nothing at step 150 marks the run that later collapsed. These numbers cover attention modules only, because the stats files store singular values for nothing else. Code is in `scripts/17_adapter_conditioning.py`, outputs in `artifacts/conditioning/`.

## Question

In a looped model the same layer 6 to 17 weights are applied three times per forward pass. A $B$ matrix that is close to rank one, or badly conditioned, puts the whole update along one output direction, and three applications could amplify that direction. Are the looped $B$ matrices closer to rank one than the unlooped ones? And does their spectrum change before or at a collapse?

## Method

`scripts/train_lib.py` stores, for each exported adapter, the singular values $\sigma_1 \ge \dots \ge \sigma_8$ of $B$ (shape $d_{\text{out}} \times 8$) in the field `B_sv`. It does so for the six attention modules (`attn.gate_attn`, `attn.wk_dv`, `attn.wo_ud`, `attn.wq_du`, `attn.wr_du`, `attn.wv_dv`) and not for the MLP experts or `lm_head`. No weights are on disk, so nothing else can be computed offline.

For each tensor let $p_i = \sigma_i^2 / \sum_j \sigma_j^2$, the share of the squared Frobenius norm in direction $i$. Then

$$\text{erank} = \exp\Big(-\sum_{i=1}^{8} p_i \log p_i\Big), \qquad \text{top share} = p_1 = \frac{\sigma_1^2}{\sum_j \sigma_j^2}.$$

The effective rank is 1 for a rank-one $B$ and 8 when all singular values are equal. For example $p = (0.5, 0.5, 0, \dots)$ gives $\text{erank} = 2$. The script also stores $\log_{10}(\sigma_1/\sigma_8)$ as a condition number. Tensors with $B = 0$ (step 0) are skipped. Aggregates are plain means over tensors. A block has 36 tensors (prelude and coda, 6 layers by 6 modules) or 72 (loop). "Loop minus prelude" is computed per module and then averaged over the six modules, and the tables also count in how many of the six modules the sign holds.

Two noise references are used.

- **Seed gap.** Runs with LoRA seed 0 and seed 1 under otherwise equal settings.
- **Rerun gap.** The 100-step and 250-step single-condition runs share every setting except the export schedule, so at step 100 they are reruns of each other. The service is not deterministic (note 14), so they differ.

## Which runs have `B_sv`

Every SGD-mode run, the low-rate AdamW control, the single-condition runs and the replay arms have it. These files do not, because they were written before the field was added.

- `e2_pilot/adamw_lr5.4e-4` (steps 0 and 100)
- `e2_pilot/dimuon_lr1.6e-2` (steps 0 and 50)
- `e2_pilot/dimuon_test3`, `e2_pilot/test5`, `e2_pilot/attempt1_killed`

So the AdamW and Dimuon pilots of note 09 cannot be compared. The closest substitute is the low-rate AdamW control of note 11 (`e2_controls/adamw_lr2.5e-5`, 150 steps), which differs from the pilot in learning rate.

## Results

Each table gives mean effective rank, with mean top share in a second group of columns.

### (a) Optimizer

| Run | Step | erank prelude | erank loop | erank coda | top prelude | top loop | top coda |
|---|---|---|---|---|---|---|---|
| SGD-mode pilot, $\eta_{\text{eff}} = 2.9 \times 10^{-4}$ | 150 | 4.26 | 4.24 | 2.50 | 0.535 | 0.533 | 0.745 |
| Low-rate AdamW control, lr $2.5 \times 10^{-5}$ | 150 | 5.77 | 4.47 | 2.57 | 0.386 | 0.524 | 0.753 |
| AdamW pilot | 100 | no `B_sv` | | | | | |
| Dimuon pilot | 50 | no `B_sv` | | | | | |

- The coda is the most rank-one block under both optimizers, at 2.50 and 2.57.
- The AdamW control's prelude is less rank-one than its loop (5.77 against 4.47, loop below prelude in all 6 modules). In the SGD-mode pilot the two are equal (4.26 and 4.24). Each is one run. The only noise reference is from SGD mode, where the seed gap in prelude effective rank reaches 0.42 (table b). The AdamW gap of 1.30 is three times that, but a seed gap measured under AdamW does not exist.
- At step 1 the ten mixed-k SGD-mode runs, at six rates from $1.7 \times 10^{-4}$ to $2 \times 10^{-3}$, had nearly the same block means (prelude 3.95 to 4.00, loop 3.60 to 3.62, coda 2.14). With $B = 0$ at init, the first SGD-mode step is $B_1 \propto -g_B$, so this pattern belongs to the first gradient. The AdamW control's first step is a sign step and gave 6.52, 6.14 and 4.81, yet its coda had fallen to 2.57 by step 150.

### (b) k = 2 against k = 4, step 100

| Run | erank prelude | erank loop | erank coda | loop minus prelude | modules with loop above prelude |
|---|---|---|---|---|---|
| k = 2, seed 0 | 4.41 | 4.22 | 2.45 | $-0.19$ | 2 of 6 |
| k = 2, seed 1 | 4.83 | 4.33 | 2.48 | $-0.49$ | 0 of 6 |
| k = 4, seed 0 | 4.17 | 4.22 | 2.48 | $+0.05$ | 4 of 6 |
| k = 4, seed 1 | 4.37 | 4.11 | 2.42 | $-0.26$ | 2 of 6 |
| k = 2, seed 0, rerun (250-step run) | 4.25 | 4.06 | 2.47 | $-0.20$ | 3 of 6 |
| k = 4, seed 0, rerun | 4.19 | 4.28 | 2.45 | $+0.09$ | 4 of 6 |
| k = 4, seed 1, rerun | 4.39 | 4.22 | 2.46 | $-0.17$ | 2 of 6 |

- Loop effective rank is 4.22 and 4.33 for k = 2 and 4.22 and 4.11 for k = 4. The k = 2 to k = 4 gap in seed means is 0.11. The seed gap within k = 4 is 0.11 and the rerun gaps are 0.06 to 0.17. So the task depth has no visible effect on loop conditioning.
- Loop minus prelude ranges from $-0.49$ to $+0.09$ over the seven exports. The seed gap within k = 2 is 0.30 and within k = 4 is 0.31. The loop is not reliably closer to rank one than the prelude.
- Loop minus coda is $+1.58$ to $+1.85$ in all seven exports and positive in all 6 modules each time, so the coda is closer to rank one by far more than any noise reference.
- Top share and $\log_{10}(\sigma_1/\sigma_8)$ say the same. The coda has top share 0.74 to 0.76 and $\log_{10}$ condition 1.14 to 1.18 ($\sigma_1/\sigma_8 \approx 14$). Loop and prelude have top share 0.47 to 0.55 and $\log_{10}$ condition 0.69 to 0.81.

![Effective rank by layer](../artifacts/conditioning/erank_by_layer.png)

The per-layer profile is shared by all runs. Effective rank is 4 to 5.4 in layers 0 to 3, dips in layers 4 and 5, is mostly 4 to 5 through the loop, and falls to 2 to 3 in layers 18 to 23. The fall happens between layers 17 and 19, at the loop exit. Nothing similar happens at the loop entry.

### (c) The late collapse

Seed 0 and seed 1 long runs, k = 4.

| Run | Step | erank prelude | erank loop | erank coda | top loop | $\log_{10}$ cond loop |
|---|---|---|---|---|---|---|
| seed 0 | 50 | 4.00 | 3.72 | 2.22 | 0.594 | 0.890 |
| seed 0 | 100 | 4.19 | 4.28 | 2.45 | 0.532 | 0.776 |
| seed 0 | 150 | 4.39 | 4.50 | 2.53 | 0.510 | 0.735 |
| seed 0 | 200, after collapse | 4.87 | 3.86 | 2.58 | 0.595 | 0.831 |
| seed 0 | 250 | 4.84 | 3.77 | 2.64 | 0.605 | 0.849 |
| seed 1 | 50 | 4.15 | 3.75 | 2.25 | 0.591 | 0.876 |
| seed 1 | 100 | 4.39 | 4.22 | 2.46 | 0.536 | 0.782 |
| seed 1 | 150 | 4.52 | 4.37 | 2.59 | 0.521 | 0.754 |
| seed 1 | 200 | 4.56 | 4.40 | 2.60 | 0.518 | 0.748 |
| seed 1 | 250 | 4.62 | 4.41 | 2.61 | 0.517 | 0.746 |

Replay arms of note 14, all from the seed-0 step-150 state, at step 200. "Above 2" means a train loss above 2 somewhere in steps 151 to 200.

| Arm | Above 2 | erank prelude | erank loop | erank coda | top loop | $\log_{10}$ cond loop |
|---|---|---|---|---|---|---|
| A, exact replay | yes, recovered | 4.89 | 4.52 | 2.58 | 0.510 | 0.726 |
| A2, exact replay | no | 4.83 | 4.60 | 2.53 | 0.503 | 0.717 |
| B1500, clip 1500 | no | 4.51 | 4.55 | 2.54 | 0.506 | 0.725 |
| B150, clip 150 | no | 4.41 | 4.51 | 2.53 | 0.508 | 0.733 |
| C, half step | no | 4.40 | 4.51 | 2.53 | 0.509 | 0.733 |
| D, new data order | yes, partly recovered | 4.82 | 4.64 | 2.56 | 0.501 | 0.709 |

![Effective rank by block across training](../artifacts/conditioning/erank_trajectory.png)

- **Before the collapse, nothing stands out.** From step 50 to 150 both seeds rise in every block by similar amounts. At step 150 seed 0 has loop minus prelude $+0.11$ and seed 1 has $-0.15$. That gap of 0.26 matches the seed gap already present at step 100 ($+0.05$ and $+0.09$ against $-0.26$ and $-0.17$), when neither run was spiking. The exports are 50 steps apart and the collapse is at step 184, so the 34 steps before it are not covered.
- **At the collapse, the loop moved toward rank one.** Loop effective rank fell by 0.64, from 4.50 to 3.86, and stayed at 3.77 at step 250. Seed 1 changed by $+0.02$ over the same 50 steps. The six replays ended at 4.51 to 4.64, a spread of 0.13, and the original is 0.64 below the lowest of them. Loop top share rose from 0.510 to 0.595 against 0.501 to 0.510 in the replays.
- **The drop sits in layers 9 to 17 and in `attn.wo_ud`.** The mean over layers 9 to 17 fell from 4.45 to 3.52 (replays 4.34 to 4.50). Layers 6 to 8 rose from 4.65 to 4.89, inside the replay range of 4.66 to 5.06. Among modules, `attn.wo_ud` in the loop fell most, from 3.63 to 2.44, with top share 0.613 to 0.780. The replays ended at 3.33 to 3.63 and top share 0.614 to 0.658. Note 14 found that `attn.wo_ud` also grew most in norm at the collapse.
- **The two replays that also blew up did not show the drop.** A and D went above loss 2 and recovered at least partly, and their loop effective rank (4.52 and 4.64) is inside the range of the four that did not. So the rank drop goes with the lasting collapse of the original and not with a loss spike as such. With one lasting collapse this cannot separate cause from consequence. A lower-rank loop could come from 16 steps at chance-level loss after step 184 as easily as it could drive the collapse.
- **The prelude rose with the full step size, not with the collapse.** Prelude effective rank at step 200 was 4.82 to 4.89 in the original and the three other full-step arms (A, A2, D) and 4.40 to 4.51 in the clipped and half-step arms. A2 did not collapse, so this rise is not a collapse marker.

## What is and is not shown

Shown, for attention $B$ matrices in these runs.

- The coda (layers 18 to 23) is closest to rank one in every export with `B_sv`. Outside the collapsed state its effective rank is 1.3 to 2.1 below the loop's. That gap is at least seven times the largest seed or rerun gap in loop effective rank (0.17). The same ordering holds in the SGD-mode step-1 exports and in the low-rate AdamW control by step 150.
- The loop is not clearly closer to rank one or worse conditioned than the prelude. Loop minus prelude effective rank is negative in 42 of 48 SGD-mode exports outside the collapsed state, so the loop leans slightly toward rank one. But the values run from $-0.56$ to $+0.11$, the seed gap at step 100 is about 0.3, and the k = 4 seed-0 lineage is positive from step 100 on. 16 of the 48 exports are step-1 adapters, which reflect little more than the first gradient, so the 48 are not independent.
- Task depth (k = 2 against k = 4) has no effect on loop effective rank beyond the seed and rerun gaps.
- In the one lasting collapse, the loop's attention $B$ moved toward rank one, concentrated in layers 9 to 17 and in `attn.wo_ud`. The size of the move (0.64) is about five times the spread of six replays from the same state.

Not shown.

- The MLP experts and `lm_head`, which hold most of the adapter parameters. Their singular values were never stored.
- The AdamW and Dimuon pilots, which have no `B_sv`. The AdamW control is one run at a different rate, and no AdamW seed gap exists.
- Whether the rank drop precedes the collapse. Exports exist only at steps 150 and 200, and the collapse is at step 184.
- Whether it causes the collapse or follows from it. There is one lasting collapse, and two replays that blew up and recovered did not show the drop.
- The conditioning of the product $BA$, which is what the forward pass applies. $A$ singular values are not stored.

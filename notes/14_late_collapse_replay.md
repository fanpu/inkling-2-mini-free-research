# 14. Replaying the late collapse of the seed-0 k = 4 run

The step-184 collapse of `sgd_k4_s0_long` (note 12, update of 2026-11-28) does not repeat when the run is replayed from its step-150 state. The training service is not deterministic, so each replay follows its own path from the first update on. What does repeat is a phase of frequent loss spikes. Every replay at the original settings spiked above 0.1 on 19 to 37 of 50 steps, and two of the four such runs (the original and the new data order) collapsed for good or for a long stretch. One of the two exact replays blew up at step 160 and recovered. With gradient clipping or half the learning rate, spikes fell to 5 or 6 of 50 steps and no run went above loss 0.49. The collapse itself moved the adapter by a near-uniform factor of 2 to 3 in layers 0 to 17 and left layers 18 to 23 almost unchanged. Code is in `scripts/16_collapse_replay.py`, outputs in `artifacts/e2_collapse/`, numbers in `artifacts/e2_collapse/replay_tables.json`.

## Question

The original run scored 1.00 on k = 4 at step 150. Its loss stayed low with growing spikes, then jumped to 5.649 at step 184 and stayed near chance ($\ln 26 = 3.26$) to step 250. Total $\lVert B \rVert_F$ went from 1.913 at step 150 to 4.754 at step 200. Is this a deterministic consequence of the state at step 150, a step-size instability that a smaller or clipped step avoids, or something a particular batch triggers?

## Arms

Every arm loads the step-150 state of `sgd_k4_s0_long` (weights and Adam moments) with `create_training_client_from_state_with_optimizer`, the call train_lib uses to resume. It then trains steps 151 to 200 on k = 4 only, evaluates once at step 200 on k = 4, k = 1 and reverse (30 examples each), and exports the adapter once. The shared settings are those of the original run. They are AdamW with $\epsilon = 10^4$ and learning rate 2.9, so $\eta_{\text{eff}} = 2.9/10^4 = 2.9 \times 10^{-4}$, $\beta_1 = 0.9$, $\beta_2 = 0.95$, weight decay 0, rank 8, LoRA seed 0, batch 32. The data for step $s$ (counted from 0) uses seed $1000000 \cdot d + s$ with data seed $d$, so $d = 1$ reproduces the original batches.

| Arm | Change from the original | Why |
|---|---|---|
| A, exact replay | none | Does it collapse again at step 184? |
| A2, second exact replay | none | Added after A diverged from the original, to see a second sample |
| B1500 | `grad_clip_norm` 1500 | Clip at about the gradient norm of the first step |
| B150 | `grad_clip_norm` 150 | A tenth of that, a guess |
| C, half step | learning rate 1.45 ($\eta_{\text{eff}} = 1.45 \times 10^{-4}$), $\epsilon$ still $10^4$ | Is it a step-size instability? |
| D, new data order | data seed 2 for steps 151 to 200 | Is it tied to the batches of steps 151 to 184? |

The only harness change is two new `Config` fields in `scripts/train_lib.py`, `init_state` and `init_step`. A run that is not resuming loads `init_state` and counts steps from `init_step`. Both default to off, so earlier scripts behave as before. Optimizer settings are sent with every `optim_step`, so a loaded state can run under a new learning rate or clip without further changes.

### Choice of the clip values

Tinker does not report gradient norms, so the threshold comes from the readout of notes 04 and 08. At LoRA init $B = 0$, and in SGD mode with $\lvert g \rvert \ll \epsilon$ the first Adam step is $\Delta B = -\eta_{\text{eff}} \, g$. The global gradient norm of step 1 is then $\lVert g_1 \rVert = \lVert B_1 \rVert_F / \eta_{\text{eff}}$. The step-1 adapters of the 100-step k = 4 runs give $0.450 / (2.9 \times 10^{-4}) = 1552$ (LoRA seed 0) and $0.421 / (2.9 \times 10^{-4}) = 1451$ (LoRA seed 1). The batch loss sum at that step was 164.7 (mean 5.15 per example). The largest entry gives $u = \lvert \Delta B \rvert / \text{lr} = 0.0049$, so the linear readout is off by under 0.5%. Note 08 measured larger norms (2907 and 3560 for k = 4), but at rank 2, where the LoRA scale $\alpha / r$ differs, so it is not used here.

B1500 therefore caps every gradient at about the size of the step-1 gradient, when the loss was at its highest. B150 is a guess. If the gradient norm scaled with the loss sum as it does at step 1 (about 9.4 per unit), a spike of mean loss 0.3 (sum 9.6) would have norm near 90 and would not be clipped by either value. That proportionality is not measured, and after step 1 the norm also includes the $A$ gradients, which are zero at init. So neither value is known to bind on any given step.

## Results

"Collapsed" means a train loss above 2 at some step from 151 to 200. A step's loss is computed before that step's update.

| Arm | Collapsed | First step with loss above 2 | Largest loss (step) | Steps with loss above 0.1, of 50 | Mean loss, steps 191 to 200 | k = 4 accuracy at 200 | $\lVert B \rVert_F$ at 200 | $M$ at 200 |
|---|---|---|---|---|---|---|---|---|
| Original | yes | 184 | 5.649 (184) | 26 | 3.480 | 0.07 | 4.754 | 0.650 |
| A, exact replay | yes, recovered | 160 | 3.145 (160) | 21 | 0.021 | 1.00 | 2.710 | 0.627 |
| A2, exact replay | no | none | 0.560 (185) | 19 | 0.053 | 0.93 | 2.249 | 0.599 |
| B1500, clip 1500 | no | none | 0.325 (169) | 6 | 0.024 | 1.00 | 2.027 | 0.610 |
| B150, clip 150 | no | none | 0.387 (179) | 5 | 0.007 | 1.00 | 1.943 | 0.606 |
| C, half step | no | none | 0.490 (185) | 5 | 0.047 | 1.00 | 1.927 | 0.604 |
| D, new data order | yes, partly recovered | 185 | 6.037 (185) | 37 | 1.170 | 0.73 | 2.417 | 0.624 |

At step 150 the adapter had $\lVert B \rVert_F = 1.913$ and $M = 0.603$, where $M$ is the share of the looped squared $B$ norm in layers 10 to 13 (note 12). Accuracy at step 200 on k = 1 was 0.07 to 0.10 in every replay arm, and on reverse 0.03 to 0.43. No API errors or SDK warnings were logged in any arm.

### How deterministic the service is

The step-151 loss of A, A2, B1500, B150 and C equals the original to every printed digit (0.15504110156234674). The loaded weights are therefore the step-150 weights, and the forward pass on the same batch is reproducible. The loss at step 152 already differs. It was 0.00604 in the original, 0.00738 in A and 0.01297 in A2, so the update of step 151 differs between runs. The same happens without any state loading. Fresh runs with identical settings (the 100-step and 250-step runs of note 12) agree at step 1, differ from step 2 on, and differ by more than 1% from step 2, 4 or 5 on. So the gap between A and the original is what this service does with any two runs, and does not point to a problem with restoring the optimizer state. These runs cannot rule out a small difference in the restored Adam state on top of that.

After the first update the paths separate. A blew up at step 160 (3.145), stayed between 0.19 and 1.35 to step 172, and was back below 0.1 by step 190. A2 never went above 0.56. Neither collapsed at step 184.

### What kind of instability

- The collapse is not a fixed consequence of the step-150 state. Two exact replays did not repeat it at step 184.
- The state at step 150 is unstable at the original step size. All four full-step runs spiked above 0.1 on 19 to 37 of 50 steps. Three of the four had at least one step above 2 (the original, A and D).
- A smaller or clipped step removes most spikes in this sample. B1500, B150 and C had 5 or 6 spikes above 0.1 and none above 0.49. This fits a step-size instability, where the loss surface near this state is too sharp for $\eta_{\text{eff}} = 2.9 \times 10^{-4}$ but not for half of it. Notes 11 and 13 put the edge of a fresh all-modules run between $\eta_{\text{eff}} = 5 \times 10^{-4}$ and $8.7 \times 10^{-4}$, above the rate used here. If this reading is right, the edge has fallen below $2.9 \times 10^{-4}$ by step 150.
- Clipping at 1500 helped as much as clipping at 150. If that is not chance, the gradient norm in this phase must sometimes exceed 1500 even though the loss is far below its step-1 value, so the spikes come with large gradients. With one run per arm and the service noise above, chance cannot be excluded.
- A new data order did not avoid the instability. D collapsed at step 185 and had the most spikes. So the original batches of steps 151 to 184 are not what caused it.
- A collapse can recover. A was back at k = 4 accuracy 1.00 by step 200 and D at 0.73, while the original stayed near chance to step 250. All three runs that went above loss 2 ended with a larger adapter (2.417 to 4.754) than the four that did not (1.927 to 2.249).

## Where the collapse moved the adapter

This part uses only the existing exports `adapter_stats_step150.json` and `adapter_stats_step200.json` of `sgd_k4_s0_long`. For each layer the $B$ norm is the square root of the summed squared Frobenius norms over the modules in that group. The table gives the ratio of the step-200 norm to the step-150 norm over a block of layers.

| Modules | All layers | Prelude 0 to 5 | Loop 6 to 17 | Coda 18 to 23 |
|---|---|---|---|---|
| All | 2.49 | 2.37 | 2.50 | 1.11 |
| Attention | 2.66 | 2.47 | 2.68 | 1.11 |
| MLP experts | 1.91 | 2.19 | 1.89 | 1.14 |
| `attn.wo_ud` | 2.80 | 2.46 | 2.81 | 1.19 |
| `attn.wq_du` | 2.57 | 3.01 | 2.60 | 1.05 |
| `attn.wk_dv` | 2.55 | 2.58 | 2.59 | 1.09 |
| `attn.wr_du` | 2.33 | 2.54 | 2.34 | 1.10 |
| `attn.gate_attn` | 2.28 | 2.59 | 2.29 | 1.18 |
| `attn.wv_dv` | 2.14 | 2.33 | 2.15 | 1.08 |
| `mlp.experts.w3` | 1.93 | 2.18 | 1.93 | 1.15 |
| `mlp.experts.w1` | 1.90 | 2.20 | 1.89 | 1.14 |
| `mlp.experts.w2` | 1.78 | 2.18 | 1.75 | 1.10 |

The `lm_head` $B$ norm went from 0.055 to 0.063 (ratio 1.14).

![Ratio of B norm at step 200 to step 150 by layer](../artifacts/e2_collapse/layer_ratio_collapse.png)

- The jump is not concentrated in the loop. Layers 0 to 17 all grew by a factor between 2.02 and 2.97, and the loop (2.50) and prelude (2.37) differ little. The coda, layers 18 to 23, grew by only 1.09 to 1.20.
- Attention grew more than the MLP experts (2.66 against 1.91), most in the loop (2.68 against 1.89). Note 13 found that attention also has the lower stability edge when trained alone. The output projection `attn.wo_ud` grew most (2.81 in the loop) and holds 0.68 of the attention squared norm at step 150 ($1.359^2 / 1.645^2$).
- Layers 11 and 12 received 0.26 and 0.29 of the added squared norm. They already held 0.21 and 0.25 of the squared norm at step 150, and their ratios (2.71 and 2.65) are close to the loop's 2.50. So the collapse scaled up the profile that was already there in layers 0 to 17 and did not open new directions in particular layers. Because the coda barely grew, the looped share $S$ rose from 0.960 to 0.970 and $M$ from 0.603 to 0.650.
- The two replays that went above loss 2 grew in the same shape. Their per-layer ratio profiles have cosine 0.989 (A) and 0.975 (D) with the original's.

## What is and is not established

Established, for this state of this run.

- The training service gives different updates for identical inputs from the first update on, so no run here replays the original step for step.
- From the step-150 state, steps at $\eta_{\text{eff}} = 2.9 \times 10^{-4}$ produce frequent loss spikes and sometimes a blow-up. Halving the step or clipping the gradient at 150 or 1500 gave far fewer spikes in one run each.
- The original collapse grew $B$ by a factor of about 2.5 in layers 0 to 17, more in attention than in the MLP experts, and left layers 18 to 23 nearly unchanged.

Not established.

- How often a collapse happens. There are 4 full-step runs from one state, one LoRA seed and one data seed. The seed-1 k = 4 run of note 12 had 2 spikes above 0.1 in steps 151 to 250 and did not collapse.
- That clipping or the half step prevents collapse. Each is one run of 50 steps, and the exact replay A2 did not collapse either.
- Which clip value binds. No gradient norms are observable after step 1.
- Why the instability starts after the run has converged. A sharpness that grows during training would explain an edge that falls below the training rate, but this note did not measure sharpness.
- Whether recovery or a lasting collapse depends on anything other than chance. A and D recovered and the original did not, and each was a single run.

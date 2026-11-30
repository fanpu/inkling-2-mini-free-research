# 17. Where training becomes nondeterministic

The forward pass of the training client is bit-deterministic. So is the loss returned by `forward_backward`. The gradient is not. Two fresh clients with the same seed, the same batch and bit-identical losses produced $B$ gradients that differ by 7.9% in relative Frobenius norm. That is about 10 times the bfloat16 machine epsilon. The difference is exactly zero in layers 20 to 23 and in `lm_head`. It is 2.9% at layer 19 and grows towards the input, to 7.7% over the looped layers 6 to 17 and 11.1% over the prelude 0 to 5. One update from a reloaded step-150 state then gives batch-2 losses that differ by up to 74% between reloads. Code is in `scripts/19_train_determinism.py`, outputs in `artifacts/train_determinism/`, numbers in `artifacts/train_determinism/tables.json`.

## Question

Replays from one saved state reproduce the first loss bit for bit and differ from the second step on (note 14). The sampler is bit-deterministic (note 16). Which part of the training path gives different results for identical inputs, and how large is the difference?

## The state used

The step-150 state of `sgd_k4_s0_long` was saved with a 24 hour TTL and had expired. Its path returns 404 and the account lists no checkpoints. So the script first retrains the same configuration for 150 steps and saves a new step-150 state with a 30 day TTL (`regen`). The settings are those of note 14. They are AdamW with $\epsilon = 10^4$ and learning rate 2.9 ($\eta_{\text{eff}} = 2.9 \times 10^{-4}$), $\beta_1 = 0.9$, $\beta_2 = 0.95$, weight decay 0, rank 8, LoRA seed 0, data seed 1, batch 32, k = 4 only. Because training is nondeterministic, this is a new state and not the old one.

| | Original run | Retrained run |
|---|---|---|
| Loss at step 1 | 5.146230444312096 | 5.146230444312096 |
| Loss at step 2 | 3.272 | 3.241 |
| k = 4 accuracy at 150 | 1.00 | 1.00 |
| k = 1 and reverse accuracy at 150 | 0.07 and 0.30 | 0.03 and 0.57 |
| $\lVert B \rVert_F$ at 150 | 1.914 | 1.784 |
| Mean loss, steps 141 to 150 | 0.014 | 0.040 |
| Steps with loss above 0.1, steps 101 to 150 | 20 | 11 |
| Largest loss, steps 101 to 150 | 0.623 | 0.761 |

The new state path is `tinker://138b7104-a35d-5c26-8ee2-b89d87c4b041:train:0/weights/det_regen_s150-s150`.

## What the training client returns (tinker 0.40.1)

- `forward(data, "cross_entropy")` and `forward_backward(data, "cross_entropy")` both return a `ForwardBackwardOutput`. Each example carries `logprobs` and `elementwise_loss` per target token. The `metrics` are `loss:sum`, five expert-routing statistics (`e_frac_with_tokens:mean`, `e_frac_oversubscribed:mean`, `e_max_violation:mean`, `e_max_violation:max`, `e_min_violation:mean`) and `clock_cycle:unique`.
- `optim_step` returns `OptimStepResponse` with a `metrics` field. It was empty in every call here.
- No call returns gradients or gradient norms. The only way to see a gradient is an adapter export after one step (note 04).

## Method

Batch 1 is the step-151 batch and batch 2 the step-152 batch of data seed 1 (32 examples each, 173 tokens, 5536 scored positions per batch). The per-example loss is minus the log-probability of the answer token. Every comparison is against the first repeat.

1. One client loaded from the state with optimizer (`create_training_client_from_state_with_optimizer`, as arm A of note 14). `forward` on batch 1, 8 times in sequence.
2. On the same client, `forward_backward` on batch 1, 8 times with no `optim_step`. Then one `optim_step` and a `forward` on batch 2.
3. $R = 4$ fresh loads of the state, each with its own `ServiceClient`. Each does `forward` on batch 2, `forward_backward` on batch 1, `optim_step` with the original settings, then `forward` on batch 2.
4. Two fresh rank-8 clients with LoRA seed 0. Each does `forward_backward` on batch 1 and one AdamW step with $\eta = \epsilon = 10^3$, then exports the adapter. Since $B = 0$ at init, the first Adam step is $\Delta B = -\eta \, g / (\lvert g \rvert + \epsilon)$ per entry, with $g$ the gradient. The largest $u = \lvert \Delta B \rvert / \eta$ was 0.053, so $\Delta B$ is close to linear in $g$. The relative difference of $g$ recovered by the exact inverse of note 04 equals that of $B$ to three digits (0.0790 both). Both 371 MB files were deleted after the comparison.

For scale, the float32 machine epsilon is $2^{-23} \approx 1.2 \times 10^{-7}$ and the bfloat16 one is $2^{-7} \approx 7.8 \times 10^{-3}$.

## Results

### Tests 1 and 2. Repeated forward and forward-backward

All 8 `forward` calls returned bit-identical log-probabilities at all 5536 positions. So did all 8 `forward_backward` calls, and they also equal the `forward` values. The routing statistics and `loss:sum` were identical too. Only `clock_cycle:unique` changed between calls. The batch-1 mean loss was 0.01066469366196543 in every call.

The SDK says nothing about whether gradients accumulate over `forward_backward` calls without an `optim_step`. The returned losses cannot depend on that, because no call changes the weights, so tests 1 and 2 hold either way. The check after test 2 does not settle the question. After 8 `forward_backward` calls and one step the batch-2 loss was 0.00820. After one call and one step (test 3) it ranged from 0.00487 to 0.00846. The 8-call value lies inside that range, and the range is too wide to tell an 8-fold gradient from a single one.

### Test 3. One update from fresh reloads

| Reload | Batch-1 loss in `forward_backward` | Batch-2 loss before the step | Batch-2 loss after the step | Relative difference from reload 0 |
|---|---|---|---|---|
| 0 | 0.01066469366196543 | 0.0046688603315487853 | 0.004872 | 0 |
| 1 | same | same | 0.005326 | 0.093 |
| 2 | same | same | 0.007564 | 0.552 |
| 3 | same | same | 0.008464 | 0.737 |

Before the step, all four reloads agree bit for bit on both batches. After the step, all 32 per-example batch-2 losses differ between any two reloads. The median per-example relative difference from reload 0 is 0.39 to 0.47. The routing statistics also differ after the step. So the loaded state is identical and the update is not.

The spread is large next to the effect of the update. The step moved the mean batch-2 loss up by 0.0019 on average, while the four values span 0.0036, 1.9 times that change. A difference in only the last bits of the update would be expected to move the loss by far less than the update itself. The update therefore differs by an amount comparable to the part of the update that matters for batch 2.

### Test 4. Two gradients of the same batch

The two clients gave bit-identical batch losses (mean 5.351801373064518), identical routing statistics and identical $A$ matrices. The exported tensors are float32.

| Block | $B$ entries | Bit-equal entries | Relative Frobenius difference of $B$ |
|---|---|---|---|
| All layers and `lm_head` | 60.8 M | 30.8% | 0.079 |
| Prelude, layers 0 to 5 | 14.8 M | 9.2% | 0.111 |
| Loop, layers 6 to 17 | 29.6 M | 14.9% | 0.077 |
| Coda, layers 18 to 23 | 14.8 M | 76.9% | 0.022 |
| `lm_head` | 1.6 M | 100% | 0 |

The relative Frobenius difference is $\lVert B_1 - B_2 \rVert_F / \lVert B_1 \rVert_F$ over the block. Entrywise, the median of $\lvert B_1 - B_2 \rvert / \max(\lvert B_1 \rvert, \lvert B_2 \rvert)$ over nonzero entries is 0.080 in the loop, and the 99th percentile is 1.46. A value above 1 means the sign flipped, which happened for 1.27 M of the 60.8 M entries (2.1%).

![Relative difference of the B gradient by layer](../artifacts/train_determinism/grad_diff_by_layer.png)

- Layers 20 to 23 and `lm_head` are bit-identical. The difference first appears at layer 19 (0.029) and is 0.060 at layer 18.
- Below that it grows towards the input. Per layer it is 0.064 to 0.094 in the loop and 0.103 to 0.118 in the prelude.
- The loop is not noisier than the other layers. It sits between the coda and the prelude, as its depth would predict.
- Attention and the MLP experts follow the same profile. The MLP experts are higher at most layers, by at most 0.021.

## What this shows and what it does not

It shows the following, for this service on 2026-11-30.

- With fixed weights, the training forward pass and the loss of `forward_backward` repeat bit for bit, on one client and across reloads.
- The $B$ gradient does not repeat. Two clients with the same seed and batch differ by 7.9% overall, about 10 times the bfloat16 epsilon and $6.6 \times 10^5$ times the float32 one. That is far above rounding of a single float32 operation and of the order of accumulated bfloat16 error.
- The difference is zero at the output end and grows with the number of layers the backward pass has crossed. The first nonzero layer is 19.
- One SGD-mode update from the step-150 state already changes the next batch's loss by up to 74% between reloads.

It does not show the following.

- The mechanism. A sum whose order varies between runs (for example atomic additions in a backward kernel) would fit a difference that starts at one layer and then propagates. No such kernel was observed. Why layers 20 to 23 are exact is not known.
- Whether the optimizer arithmetic adds anything. Test 4 isolates the gradient, but test 3 cannot separate gradient noise from optimizer noise.
- Whether gradients accumulate across `forward_backward` calls without an `optim_step`.
- How the gradient noise behaves at the step-150 state. Test 4 used a fresh LoRA init, where $B = 0$ and $A$ gets no gradient.
- Two clients give one difference per entry. Whether a third would sit at the same distance was not tested.

One consequence for earlier notes is a reading, not a test. Note 04 reported that its gradient readout agreed with itself to about 8% ($\epsilon = 10^3$ against $10^4$, error 0.076) and that per-tensor norms repeated to within 6.3% across clients. Those numbers are the size of the run-to-run gradient difference measured here. So they may be service noise rather than readout error.

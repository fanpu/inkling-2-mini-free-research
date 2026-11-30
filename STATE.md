# Project State

**Last updated:** 2026-11-30
**Phase:** Phase 1. All three hypotheses have a first answer. Open work is the late-training instability in SGD mode (note 14), Dimuon's step rule and the write-up.

## Verified facts

Details and sources are in the notes. Each line here has been checked by a script or a downloaded file in this repo.

- The free-tier model ID trains and samples at $0 with both AdamW and Dimuon, and adapters can be exported and downloaded (note 02).
- Inkling 2 Mini has 24 layers. Layers 6 to 17 run 3 times with shared weights (note 01).
- LoRA covers attention, MoE experts and the unembedding in every layer, one adapter per physical layer, so a looped layer's adapter is reused on all 3 passes. The loop controllers and cross-pass queries get no adapter (note 02).
- Tinker has no per-layer LoRA selection. Dimuon has no weight decay. AdamW has decoupled weight decay (note 02).
- At step one only B moves. AdamW takes a sign step. Dimuon takes a near-orthogonal step of the same Frobenius norm in every attention matrix. At the same learning rate the AdamW step is about 61 times larger (note 02).
- The three passes are not chained. Each restarts from layer 5's output and reads a gated message from the previous pass, and the gate was closed at the start of TML's training (note 01, read from TML's release post).
- In the gated scalar model the looped layer's relative sensitivity is between 1 and 3 times an ordinary layer's, depending on gate gain (note 03).
- Uploading external weights is disabled for this organization (HTTP 400), so edited adapters cannot be evaluated (note 05).
- `lora_alpha` is 32 at rank 2 as well as rank 8 (note 05).
- Training clients must run one at a time. An unclosed `ServiceClient` stalls the next training client for over 15 minutes with "concurrent training clients rate limit hit". Sampling ran 433 and 213 requests with no throttling (notes 04, 06, 07).
- `effort=0.0` does not stop reasoning. Prefilling `<|message_model|><|content_text|>Answer:` does (note 06).
- Untuned accuracy on pointer chasing is 0.98, 1.00, 0.35, 0.10, 0.00, 0.00 for k = 0, 1, 2, 3, 4, 6, on 60 examples each (note 06).
- Single-table reverse lookup is the hard one-hop control at 0.53 on 40 examples. Most of its errors are forward lookups (note 07).
- One AdamW step with `eps = lr = 1e3` reads raw B gradients through the exact inverse $|g| = \epsilon u/(1-u)$, $u = |\Delta B|/\text{lr}$. Per-tensor norms reproduce within about 6% (note 04).
- On small pointer-chasing batches the looped layers' B-gradient norms are about 2 times the unlooped ones after removing a linear depth trend (1.8 to 2.7 by module type). There is a sharp drop from layer 17 to 18 in every module type. The rise from layer 5 to 6 appears only in some. This suggests H1 but does not establish it (note 04).
- At initialisation the looped share of squared B-gradient norm is 0.93 at k = 1 and 0.95 for k = 2 to 6 and for the reverse control. It does not grow with hop count (note 08).
- Training on a mix of k = 2, 3, 4 at rank 8 reaches accuracy 1.00 on those in 100 steps with AdamW (lr 5.4e-4) and 50 steps with Dimuon (lr 1.6e-2). A step takes about 12 s (note 09).
- Both trained adapters clamp the hop count to between 2 and 4 on every prompt. k = 1 and reverse fall to near 0 and k = 6 stays at 0 (note 09).
- Both trained adapters put about half their squared norm in looped layers (0.45 to 0.51), the even-spread value, with no step at layers 6 or 18. One run each (note 09).
- AdamW with `eps = 1e4` acts as SGD with momentum at effective rate `lr/eps` (SGD mode). Its first step is linear in the gradient to within 0.6% (note 10).
- SGD mode at effective rate 2.9e-4 puts 0.95 of the adapter's squared norm in looped layers, with layer 6 over 5 at 2.17 and layer 18 over 17 at 0.12. It keeps k = 1 at 0.90 and reverse at 1.00 while learning k = 2, 3, 4. One run (note 10).
- SGD mode learns at effective rates up to 5e-4 and falls to a uniform guess over letters at 8.7e-4 and above. Switching the unembedding adapter off does not move this edge (note 11). Note 10's claim that 5e-4 collapses was wrong, that run was stopped on a plateau.
- AdamW at a low rate (2.5e-5, final B norm 2.82) still has a nearly flat profile (looped share 0.60). It keeps reverse at 0.87 but k = 1 falls to 0.33. So small movement explains part of the retained skills, not the profile (note 11).
- The SGD-mode result replicates with LoRA seed 1. Looped share 0.942 against 0.950, with k = 1 at 0.97 and reverse at 0.93 (note 12).
- H3 in its main form fails on two seeds. Adapters trained on k = 4 only and k = 2 only have the same looped share to within seed noise (differences +0.0008 and -0.0052, seed spread 0.005 to 0.011) (note 12).
- A weaker form holds on two seeds. A k = 4 adapter puts 0.075 to 0.088 more of its looped weight in layers 10 to 13 than a k = 2 adapter, against a seed spread of 0.011 to 0.025 (note 12).
- A single-condition adapter learns a fixed hop count. The k = 2 adapter takes two hops on every k = 3 and k = 4 prompt (note 12).
- In SGD mode with the unembedding off, attention-only training learns at effective rate 8.7e-4 and collapses at 1.1e-3. Experts-only learns at 1.1e-3 and collapses at 1.5e-3. Both together collapse at 8.7e-4. Measured by first-update norm, all three fit one threshold between 1.29 and 1.64, which suggests the edge is set by total step size (note 13).
- A collapsing run and a learning run differ only by a uniform rescale of the adapter over the first 10 steps. No layer range or module type grows faster (per-layer growth ratio 0.98 to 1.03) (note 13).
- At convergence the k = 4 shift toward the middle of the loop holds on both seeds. Converged k = 4 adapters put 0.128 and 0.168 more of their looped weight in layers 10 to 13 than the k = 2 adapter, against a k = 4 seed gap of 0.039. It cannot be checked at matched total B norm, because the k = 2 adapter stops growing at norm 1.09, before any k = 4 adapter has learned. Hop count, training stage and movement stay confounded (note 12, 250-step update).
- The service is not deterministic. A state reloaded with its optimizer reproduces the next loss bit for bit, and the loss one step later already differs between identical replays (note 14). Fresh runs with identical seeds differ from step 2 on. At step 100 one rerun differed by 0.056 in middle share (note 12).
- SGD mode at effective rate 2.9e-4 is not stable over long horizons. The seed-0 k = 4 run reached 1.00 at step 150, then its loss jumped from 0.035 to 5.65 at step 184 and stayed at chance, with B norm going from 1.91 to 4.75. Replays from the step-150 state do not collapse at the same step, but at the original rate 3 of 4 runs (original, one exact replay, one with new data order) go above loss 2. One run each with gradient clipping (1500 and 150) and with half the rate stayed below loss 0.5 (note 14).
- The late collapse did not recur from a regenerated step-150 state. Four runs each at the original settings, with clipping at 1500 and at half the rate (12 runs, steps 151 to 250) all stayed below loss 0.44 and ended at k = 4 accuracy 1.00. Spike counts overlap across arms (2 to 6, 1 to 8, 3 to 8 steps above loss 0.1), so the runs do not show that clipping or a smaller step helps. Zero collapses in 4 runs still allows a per-run chance up to 0.53 at 95% confidence. The regenerated state was calmer before step 150 (11 against 20 spikes in steps 101 to 150, B norm 1.784 against 1.914). The step-185 batch spiked in 11 of 12 runs, so part of the spiking is tied to particular batches (note 18).
- The collapse scaled the adapter up by 2.0 to 3.0 in every layer from 0 to 17 and by 1.11 in layers 18 to 23. Attention grew 2.66 against 1.91 for experts (note 14).
- The sampler is deterministic. 2880 identical sampling requests on the untuned model (6 conditions, 20 prompts, 8 repeats, 3 request modes) returned bit-identical top-20 log-probabilities, including calls with no prefix-cache hit. So forward-pass jitter does not grow with hop count because there is none. The nondeterminism of training replays comes from the training path, which is untested (note 16).
- Looped attention adapters are not closer to rank one than those of layers 0 to 5 (effective rank about 4.2 against 4.3 of 8, seed gap about 0.3). Layers 18 to 23 are far more rank-one (about 2.5). Hop count shows no effect. The lasting collapse lowered loop effective rank from 4.50 to 3.86 with no precursor at step 150. Singular values exist only for attention modules (note 15).
- The training nondeterminism is in the backward pass. From one saved state, `forward` and `forward_backward` losses repeat bit for bit (8 calls each, 5536 positions). After one update, the loss on a fixed second batch differs by up to 74% across 4 reloads. Two gradient readouts from identical fresh clients have identical loss and identical A, and B (the gradient image) differs by 7.9% in relative Frobenius norm, with 2.1% of entries flipping sign (note 17).
- The gradient noise grows toward the input and is not larger in the loop. It is zero in layers 20 to 23 and `lm_head`, 2.9% in layer 19, 2.2% over layers 18 to 23, 7.7% over the loop and 11.1% over layers 0 to 5 (note 17). Note 04's 6 to 8% readout disagreement is of the same size and may be this noise.
- Saved Tinker states expire. The harness saved with a 24 h TTL, so the step-150 state behind note 14 is gone. A regenerated step-150 state (30-day TTL, path in note 17) is a different state.
- In the pure-chain scalar model, looping multiplies the gradient by $K w_0^{K-1}$ and the sharpness by its square, and scale-free optimizers hide this in weight space (note 03).

## Unverified or unknown

- How Inkling 2 Mini was pretrained. The Muon claim from the first session has no source (note 01).
- Dimuon's update rule. We only have the step-one measurements.
- The exact cap on concurrent training clients. Storage is capped at 100 GB or 100 checkpoints per organization according to the docs review.
- Whether the gradient elevation in looped layers reflects output sensitivity. A B-gradient norm is a first-order loss sensitivity and sums over the 3 passes.
- Whether reverse lookup is truly one hop inside the model.

## Hypotheses

- **H1 (revised, see D-007 and D-012).** A weight change of fixed size in a looped layer changes the output more than in an unlooped layer, by a factor between 1 and 3 that reads off how open the cross-pass gates are. This is the revised P2 in note 03.
- **H2.** The largest stable learning rate, and the AdamW weight-decay level at which adapters collapse, are set by the looped layers.
- **H3.** As the hop count of the pointer-chasing task rises, a larger share of adapter weight lands in the looped layers, beyond what a harder-but-not-deeper control produces (D-011).

- In the linear looped toy model, weight sharing does not by itself make the gradient less precise or noisier. The shared gradient is a sum of T per-pass terms, and its relative error is about the per-term error divided by the cancellation ratio r. Generic loops had r between 0.39 and 1 and bf16 error 0.92 to 1.38 times the unshared stack. Near cancellation had to be constructed (eigenvalue phase gaps near 2π/T), and there error grows as 1/r. Injected backward noise grows toward the input as 0.47σ√m in the toy, which matches the direction seen on the real model (note 17) without the loop being special. Untested in the toy: nonlinear, residual, gated or non-normal loops, and LoRA factors (note 20).
- Late loss spikes come from a few examples where the converged model stops one hop early. At the regenerated step-150 weights, one example carries 0.89 of the step-185 batch loss (loss 8.627, the model gives the three-hop letter at log-probability −0.006). Over the 3200 examples of steps 151 to 250, the top 1% carry 0.63 of the loss, and in all 32 of them the strongest wrong letter is the three-hop one. Per-example loss does not depend on batch-mates (bit-identical under reordering). None of 14 simple descriptors predicts which examples are hard (largest |ρ| 0.14). All losses are at the step-150 weights, not the weights each replay had at step 185 (note 19).
- One hop short is not a general error mode. The untuned model mostly stops after one or two hops (at k = 2, 0.91 of errors are the one-hop letter, at k ≥ 4 it answers the one-hop or two-hop letter). The k = 4 trained state does a fixed four hops whatever k the prompt asks for. It answers the four-hop letter for every k ≥ 3, so all 286 errors at k = 5 are one hop short and all 282 at k = 3 are one hop long. On k = 4 it gets 299 of 300 and its runner-up is the three-hop letter in 0.81 of examples. So single-k training teaches a fixed hop count, not reading k from the prompt. One state and one example seed (note 21).
- Trained on a mix of k = 2, 3, 4, the adapter reads k from the prompt inside that range (200/200, 200/200 and 195/200 on fresh examples at step 250) and clamps to the nearest trained hop count outside it (two hops at k = 1, four hops at k = 5 and 6). Its middle share M is 0.467 at step 150 and 0.475 at 250, the same as the k = 2 adapter (0.476) and 0.13 to 0.18 below the converged k = 4 adapters, beyond the 0.056 rerun noise. Its looped share S is 0.832 to 0.844 against 0.942 to 0.960 for every earlier adapter, with the difference in layers 0 to 5. That is unexplained, since this run changed both the data seed and clipping (which acted only on step 1). One run. States saved for 30 days at `tinker://b352c036-5eaa-5940-9463-a7b09ce7cb8a:train:0/weights/mixk_s0_d24-s150` and `-s250` (note 22).
- The low looped share of the mixed-k run comes from the data seed, not clipping. Data seed 24 without clipping gives S = 0.834 (0.832 with), and data seed 1 with clipping gives 0.956. The effect is present after the first update. On data seed 24's first batch the first update has S = 0.689 with 0.307 of squared norm in layers 0 to 5, against S of 0.930 to 0.943 for seven data-seed-1 step-1 exports, and that profile persists to step 150 (cosine 0.965). Rerun and LoRA-seed gaps in S are at most 0.011. So S depends strongly on the first batch, and every earlier S number used data seed 1. Whether seed 24's first batch is unusual or seed 1's is, is untested (note 23).
- Data seed 24's first batch is an outlier, and data seed 1 is typical. Across 22 other first batches (mixed k and k = 4 only, data seeds 1 to 11) first-update S is 0.939 to 0.950 with 0.042 to 0.055 in layers 0 to 5. Seed 24 repeats at 0.707 (0.689 before, profile cosine 0.999). Its looped gradient is a normal size and the extra is in layers 0 to 5 (norm 1143 against 250 to 466), mostly attention queries and keys in layers 0 to 3. Bisection narrowed it to four k = 3 examples (indices 12 to 15). Which one and why is open. Earlier S results on data seed 1 stand. Note 22's claim that the mixed adapter's M matches the k = 2 adapter rests on the outlier batch and is unestablished (note 24).
- `.venv` broke on 2026-11-30 when Homebrew removed Python 3.12 (its `bin/python` symlink dangles). The last run used a scratchpad venv over the project's site-packages. It was repaired the same day by pointing it at the uv-managed Python 3.12.13, and numpy, tinker and mlstyle import.
- The outlier is one example, number 15 of data seed 24's first batch (path r→j→m→p, k = 3). Alone it has gradient norm 1430 with 1065 in layers 0 to 5, against 4, 9 and 30 there for examples 12 to 14. Its table has four fixed points, and swapping them in pairs leaves loss and answer about the same (9.96 against 10.01) while the gradient falls to 87. High loss alone does not do it (the two highest-loss examples of 736 have gradients 137 and 114). Why the fixed points matter is open, and another LoRA seed and constructed prompts are untested (note 25).
- On ordinary first batches, a mixed-k adapter's middle share sits between the k = 2 and k = 4 adapters. Four converged mixed runs on data seeds 1 to 3 have M of 0.513, 0.546, 0.546 and 0.564 (mean 0.542), against 0.476 for k = 2 and 0.603 and 0.643 for converged k = 4. Each run is 0.038 to 0.088 above k = 2 and 0.039 to 0.130 below k = 4, which is 0.7 to 2.3 times the 0.056 rerun noise, so the ordering holds for the group and not for any single run. Hop count, training stage and norm stay confounded, and every single-k adapter used data seed 1. Three states saved for 30 days are listed in `artifacts/mixed_k_placement/saved_states.json` (note 26).
## Next actions

1. **H2 cannot be tested with the tools available.** Module-group switches cannot separate looped from unlooped layers, since both groups put about 0.92 of their update in the loop (note 13, D-027).
2. **Late instability in SGD mode.** The repeat set (note 18) saw no collapse in 12 runs, so the collapse rate and any benefit of clipping stay unmeasured. Telling them apart would need several regenerated states with a few runs each. Keep clipping in SGD-mode runs past 150 steps (D-029). The step-185 spike is one example answered one hop short (note 19). Open: what makes those examples hard.
3. **Numerical probes.** Sampler jitter (note 16) and adapter conditioning (note 15) are done. The training noise is located in the backward pass (note 17). The toy precision study is done (note 20). Open: the mechanism of the noise on the real model, and whether per-pass gradient terms cancel there, which Tinker does not expose.
4. **Dimuon step rule.** Still unknown beyond step one.
5. **Orientation page.** Current through Step 25 (mixed-k placement on ordinary seeds).

## Files

- `README.md` is the entry point and holds the working rules for agents.
- `DECISIONS.md` is the append-only decision log.
- `RESEARCH_SEED.md` is the background from earlier threads. Some of its claims were later corrected. Where it disagrees with the notes, the notes win.
- `notes/01_architecture_config.md`, `notes/02_tinker_probe.md`, `notes/03_looped_abx_theory.md`.
- `notes/04_grad_readout_probe.md`, `notes/05_upload_probe.md`, `notes/06_task_base_accuracy.md`, `notes/07_control_search.md`.
- `scripts/03` to `07` are the probes and their analysis. `scripts/task_pointer.py` is the task generator.
- `notes/08_e0_grad_by_hops.md`, `notes/09_e2_pilots.md`.
- `scripts/train_lib.py` is the training harness (AdamW and Dimuon, per-step log, fixed eval set, resume). `scripts/08` to `10` are E0 and the pilots.
- `notes/10_e2_pilot_sgd_mode.md`, `notes/11_controls.md`. `scripts/11` and `12` are the SGD-mode pilot and the controls.
- `notes/12_e2_single_condition.md` and `scripts/13_e2_single_condition.py` are the single-condition runs.
- `notes/13_edge_by_module.md` and `scripts/14_edge_by_module.py` are the stability-edge probes.
- `scripts/15_single_condition_long.py` runs the single conditions to 250 steps (results in note 12). `notes/14_late_collapse_replay.md` and `scripts/16_collapse_replay.py` replay the late collapse from a saved state.
- `notes/18_collapse_replay2.md` and `scripts/20_collapse_replay2.py` repeat the replay with four runs per arm from the regenerated state.
- `notes/15_adapter_conditioning.md` with `scripts/17`, and `notes/16_forward_jitter.md` with `scripts/18`, are the numerical probes. `notes/17_train_determinism.md` with `scripts/19` locates the training nondeterminism.
- `notes/19_batch185.md` with `scripts/21_batch185_probe.py` gives per-example losses for the batches of steps 151 to 250.
- `notes/21_error_modes.md` with `scripts/23_error_modes.py` classifies errors by hop count for the untuned model and the k = 4 state.
- `notes/22_mixed_k.md` with `scripts/24_mixed_k.py` is the mixed hop-count run (k in 2, 3, 4) with error modes and adapter placement.
- `notes/23_mixed_k_share.md` with `scripts/25_mixed_k_share.py` traces the low looped share of the mixed-k run to the data seed.
- `notes/24_first_batch_share.md` with `scripts/26_first_batch_share.py` measures first-update looped share over 23 first batches and bisects the outlier.
- `notes/25_outlier_example.md` with `scripts/27_outlier_example.py` isolates the single example behind the outlier batch.
- `notes/26_mixed_k_placement.md` with `scripts/28_mixed_k_placement.py` measures mixed-k middle share on ordinary data seeds.
- `notes/20_toy_precision.md` with `scripts/22_toy_precision.py` is the toy-model precision and backward-noise study (local, no Tinker).
- `notes/lit/01` to `04` are sub-agent literature and documentation reviews (see D-014).
- `scripts/00_probe_free_tier.py`, `scripts/01_inspect_probe.py`, `scripts/02_looped_abx_toy.py`.
- `docs/orientation.html` is the source of the human-facing orientation page, published privately at https://claude.ai/artifact/RNJnoBSSA7htrQbjwZVWhm. Republish to that URL after editing. It follows the owner's explainer rules: one 700px column, numbered steps with one idea each, KaTeX math (MathML output), live interactives with a reset, then summary, misconceptions, blind spots and sources.

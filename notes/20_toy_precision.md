# 20. Precision and backward noise in the looped toy model

**Answer.** In the toy model, weight sharing does not make the gradient less precise or noisier by itself. It changes one thing. The shared weight's gradient is a sum of $T$ per-pass terms, and its relative error is roughly the per-term error divided by the cancellation ratio $r$ of that sum (defined below). In generic loops $r$ stayed between 0.39 and 1, and the bf16 error of the shared gradient was 0.92 to 1.38 times that of the same terms kept separate in an unshared stack. The terms nearly cancel only when the loop's eigenvalue phases and the gradient's directions line up in a specific way. There the error grows as $1/r$, reaching relative errors of 0.28 to 0.45 in bf16 at $r \approx 0.01$. Noise injected into the activation gradients grows toward the input as $0.47\,\sigma\sqrt{m}$, where $\sigma$ is the per-operation noise and $m$ the number of backward operations crossed, and the looped block is not noisier than its depth predicts unless $r$ is small. What this implies for the real model is limited and is set out in the last section.

Code is in `scripts/22_toy_precision.py` (seeded, about 5 seconds on the laptop CPU). Outputs are in `artifacts/toy_precision/`, with tables in `precision.json`, `cancellation.json`, `noise.json`, `worked.json` and `mpmath_check.json`. Every number below comes from those files.

## Model

This is the linear chain of note 03, made into matrices so that per-pass terms can point in different directions. With $d = 16$ and a batch of $n = 64$ inputs $X \in \mathbb{R}^{16 \times 64}$,

$$F = C_2 C_1 \, W^T \, P_2 P_1 X, \qquad L = \tfrac12 \lVert F - Y \rVert_F^2 .$$

$P_1, P_2$ (prelude) and $C_1, C_2$ (coda) are random orthogonal $16 \times 16$ matrices. The loop block $W$ is applied $T \in \{1, 2, 3, 6\}$ times. Three versions are compared.

- **Shared.** One matrix $W$ at all $T$ loop positions, as in a looped transformer.
- **Unshared, tied values.** $T$ separate parameters that all hold the value of $W$. The forward pass and the per-pass gradients are identical to the shared model's. Only the final sum is missing. This is the cleanest control for depth.
- **Unshared, independent.** $T$ different matrices with the same gain and rotation angle.

The loop weight is $W = \rho\, U B(\theta) U^T$, where $U$ is random orthogonal and $B(\theta)$ is block-diagonal with eight $2 \times 2$ rotations by angles $\theta k/8$, $k = 1, \dots, 8$. So $W$ is normal, every eigenvalue has modulus $\rho$ (the per-pass gain), and the eigenvalue phases are spread over $[-\theta, \theta]$. The scalar model of note 03 is the case $d = 1$.

Write $h_t$ for the input to loop pass $t = 0, \dots, T-1$ and $\delta_{t+1}$ for the gradient of $L$ with respect to that pass's output. The weight gradient of pass $t$ is $g_t = \delta_{t+1} h_t^T$, a $16 \times 16$ matrix summed over the batch. The shared gradient is $G = \sum_t g_t$. The **cancellation ratio** is

$$r = \frac{\lVert \sum_t g_t \rVert_F}{\sum_t \lVert g_t \rVert_F} \in [0, 1].$$

$r = 1$ means all terms point the same way, and $r$ near 0 means they nearly cancel.

## What can be derived

**Cancellation.** For normal $W$ with eigenvalues $\rho e^{i\phi_k}$, write $c_{kl} = \delta_{T,k} \bar h_{0,l}$ for the component of $\delta_T h_0^{*}$ in the eigenbasis (output eigenvector $k$, input eigenvector $l$). Since $h_t = W^t h_0$ and $\delta_{t+1} = (W^{T})^{T-1-t} \delta_T$, the same component of $g_t$ is $\rho^{T-1} e^{-i\phi_k (T-1)} e^{i(\phi_k - \phi_l) t} c_{kl}$. Every $g_t$ therefore has the same norm, and

$$r^2 = \frac{\sum_{kl} \lvert c_{kl} \rvert^2 D_T(\phi_k - \phi_l)^2}{\sum_{kl} \lvert c_{kl} \rvert^2}, \qquad D_T(\Delta) = \left\lvert \frac{\sin(T\Delta/2)}{T \sin(\Delta/2)} \right\rvert .$$

$D_T$ is the normalized Dirichlet kernel. Three consequences follow.

1. The gain $\rho$ drops out. Making the loop expand or contract does not change $r$.
2. When all eigenvalues share one phase (the scalar model, $W \propto I$, or a loop close to the identity) $r = 1$ and nothing cancels.
3. Terms cancel only if the gradient's weight sits on eigenvalue pairs whose phase gap $\Delta$ is near $2\pi m / T$ for an integer $m \neq 0$. If the weight is spread evenly over phase gaps that are uniform on the circle, the average of $D_T^2$ is $1/T$ and $r \approx 1/\sqrt{T}$.

**Rounding.** If each $g_t$ carries relative error $\varepsilon$ and the sum is accumulated in a format with unit roundoff $u$, the error of $G$ is at most about $(\varepsilon + (T-1)u) \sum_t \lVert g_t \rVert$, so its relative error is at most about $(\varepsilon + (T-1)u)/r$. The unit roundoff is $2^{-8} \approx 3.9 \times 10^{-3}$ for bf16, $2^{-11}$ for fp16 and $2^{-24}$ for fp32.

**Independent noise.** If each $g_t$ carries independent relative noise $\nu$, the relative noise of $G$ is $\nu \sqrt{\sum_t \lVert g_t \rVert^2} / \lVert G \rVert$, which is $\nu / (r\sqrt{T})$ when the terms have equal norms. So the shared gradient is quieter than a single layer when $r > 1/\sqrt{T}$ and noisier when $r < 1/\sqrt{T}$.

## A worked instance

Take $d = 2$, $T = 2$, no prelude or coda, $W = \mathrm{diag}(1, w)$ with $w = -255/256$, a single input $x = (0, 154/256)$ and an output error of $(1, 0)$. Both terms land in the top-right entry.

- $g_0 = 154/256 = 0.6015625$.
- $g_1 = w \cdot 154/256 = -0.599212646484375$.
- The exact sum is $154/65536 = 0.002349853515625$, so $r = 0.00196$.

In bf16 the spacing of numbers in $[0.5, 1)$ is $1/256$. $g_1 \cdot 256 = -153.398$ rounds to $-153$, so $g_1$ becomes $-0.59765625$, an error of 0.26%. The bf16 sum is then $1/256 = 0.00390625$, which is 66% too large ($102/154 = 0.662$). Kept separate, as in an unshared stack, neither term has an error above 0.26%. The bound above gives $u/r = 2.0$, so 0.66 is inside it. In fp32 the result is exact, because a product of two bf16 numbers fits in fp32. The script reproduces these values both directly and through the general forward and backward code.

## Method

- **Precision.** Weights, inputs and targets are first rounded to bf16, so every format sees the same numbers and only the arithmetic differs. Each matrix product, subtraction and addition is computed in float64 and then rounded to the format (bf16, fp16 or fp32). This mimics a kernel that accumulates in high precision and rounds its output. The shared gradient is accumulated in the format, last pass first, which is the order in which a backward pass reaches the terms. The reference is float64. 50-digit mpmath agrees with it to $2.9 \times 10^{-16}$ on a generic loop and $2.9 \times 10^{-14}$ on the most cancelling aligned loop ($r = 0.0086$), both at $T = 6$ on 16 of the 64 batch columns. Medians are over 8 seeds.
- **Operating points.** Gain $\rho = 0.5$ (small weights), 0.8, 1.0 and 1.25 with $\theta = 0.3$. The targets come from a teacher, $Y = Q X$ for a random orthogonal $Q$ rescaled to the norm of $F$, so the output error is as large as the output. "Near solution" uses $\rho = 1$ with targets equal to the float64 output plus a residual of relative size $10^{-3}$.
- **Generic sweep.** $\theta$ from 0 to 3.14, $\rho \in \{0.8, 1, 1.25\}$, $T \in \{2, 3, 6\}$, with the teacher error or a random error independent of the model.
- **Aligned sweep.** To reach small $r$ on purpose, half of $W$'s eigenvalues are $\rho$ and the other half are $\rho e^{\pm i\phi}$. The loop input lies in the rotating half and the gradient arriving at the loop output lies in the other half, so every component has phase gap $\pm\phi$ and $r = D_T(\phi)$. The angle is $\phi = (2\pi/T)(1 - s)$ with offsets $s$ from 1 down to 0.001.
- **Noise.** In float64, every backward output is multiplied entrywise by $1 + \sigma\xi$ with $\xi \sim N(0, 1)$ and $\sigma = 10^{-3}$. "Activation" noise hits the gradients passed to earlier layers, "weight" noise hits the weight-gradient products, and "all" hits both. The relative noise of a gradient is the rms over 200 draws of its relative Frobenius deviation from the noise-free gradient, averaged over 2 seeds.

## Results

### 1. Precision

Relative error against float64, medians of 8 seeds.

| Operating point | $T$ | $r$ | bf16 shared | bf16 unshared, tied | fp16 shared | fp32 shared | fp32 unshared, tied |
|---|---|---|---|---|---|---|---|
| Gain 1.0 | 1 | 1.000 | $2.89 \times 10^{-3}$ | $2.89 \times 10^{-3}$ | $3.49 \times 10^{-4}$ | $4.16 \times 10^{-8}$ | $4.16 \times 10^{-8}$ |
| Gain 1.0 | 3 | 0.986 | $3.56 \times 10^{-3}$ | $3.03 \times 10^{-3}$ | $4.43 \times 10^{-4}$ | $5.17 \times 10^{-8}$ | $4.44 \times 10^{-8}$ |
| Gain 1.0 | 6 | 0.945 | $4.05 \times 10^{-3}$ | $3.62 \times 10^{-3}$ | $5.29 \times 10^{-4}$ | $6.14 \times 10^{-8}$ | $5.35 \times 10^{-8}$ |
| Gain 0.8 | 6 | 0.945 | $4.27 \times 10^{-3}$ | $3.50 \times 10^{-3}$ | $5.09 \times 10^{-4}$ | $6.12 \times 10^{-8}$ | $5.21 \times 10^{-8}$ |
| Gain 1.25 | 6 | 0.945 | $3.91 \times 10^{-3}$ | $3.58 \times 10^{-3}$ | $5.15 \times 10^{-4}$ | $6.25 \times 10^{-8}$ | $5.31 \times 10^{-8}$ |
| Near solution | 1 | 1.000 | 1.91 | 1.91 | 0.236 | $2.83 \times 10^{-5}$ | $2.83 \times 10^{-5}$ |
| Near solution | 6 | 0.916 | 2.74 | 2.75 | 0.357 | $4.12 \times 10^{-5}$ | $4.13 \times 10^{-5}$ |

- Away from the solution, every format gives an error near its unit roundoff for every layer and every $T$. Across all gain points and $T$, the shared gradient's error is at most 1.22 times (bf16), 1.18 times (fp16) and 1.20 times (fp32) the error of the same terms kept separate. The independent unshared stack and the prelude and coda layers sit at the same level as the tied one (all values in `precision.json`).
- The small-weight point ($\rho = 0.5$) gives exactly the same errors as $\rho = 1$ (`precision.json`). The teacher targets are rescaled with $F$, so halving the loop weight halves every intermediate value, and scaling by a power of two changes no rounding in a linear model.
- Near the solution, the error is dominated by computing $F - Y$ when the two nearly agree. The rounding error in $F$ is about $u \lVert F \rVert$ and the residual is $10^{-3} \lVert F \rVert$, so the gradient's relative error should be about 1000 times larger than away from the solution. At $T = 1$ it is 660 times larger in bf16 and 680 times in fp32. bf16 gradients are then wrong by more than 100%. This has nothing to do with sharing. Shared, tied and independent stacks agree, and the error grows only mildly with $T$ (1.91 to 2.74 in bf16), as the forward error grows with depth.

### 2. Cancellation between passes

In the generic sweep, $r$ did not depend on the gain (the largest difference between gains at the same seed set was $3.8 \times 10^{-4}$), as derived. With the eigenvalue phases spread over the whole circle ($\theta = 3.14$, gain 1), the medians were these.

| Output error | $T = 2$ | $T = 3$ | $T = 6$ |
|---|---|---|---|
| Random, independent of the model | 0.715 | 0.578 | 0.453 |
| Teacher (contains the model's own output) | 0.840 | 0.781 | 0.708 |
| Prediction $1/\sqrt{T}$ for evenly spread weight | 0.707 | 0.577 | 0.408 |

The teacher error cancels less because part of it is the model's own output, which puts weight on the zero-gap pairs where $D_T = 1$. The smallest $r$ in any single generic run was 0.385. Over all generic settings, the bf16 error of the shared gradient was 0.92 to 1.38 times the error of its separate terms (fp32 0.97 to 1.42).

The aligned sweep reaches strong cancellation (Figure 1). For offsets $s \ge 0.1$, the measured $r$ matched $D_T(\phi)$ within 1.3%. Below that, $r$ stops falling at about 0.01, because rounding the inputs to bf16 tilts them slightly out of the aligned subspaces. Without that rounding, $r$ matches $D_T(\phi)$ to at least 10 digits down to $s = 0.001$ ($r = 0.0010$ to 0.0016). The error of the shared gradient follows $1/r$. A log-log fit over the gain-1 rows has slope 0.94 in bf16 and 0.93 in fp32, and (error $\times\, r / u$) ranges from 0.91 to 1.51 in bf16 (median 1.10). At the strongest cancellation, the bf16 error of the shared gradient was 0.28 to 0.45 and the fp32 error $3.8 \times 10^{-6}$ to $6.3 \times 10^{-6}$, while the separate terms stayed at bf16 errors of 0.006 to 0.008.

![bf16 error of the shared gradient against 1/r](../artifacts/toy_precision/fig1_error_vs_cancellation.png)

So there is a regime where the terms nearly cancel, and the error then follows $u/r$. It needs the loop's eigenvalue phases to differ by about $2\pi/T$ exactly along the directions the gradient uses. Neither random loops nor loops near the identity are in it.

### 3. Noise injection by depth

The positions are the layers in forward order, $P_1, P_2$, the $T$ loop passes, $C_1, C_2$. $m$ counts the backward matrix products between the output error and a position's weight gradient. It is 0 for $C_2$, 1 for $C_1$, and $T + 3$ for $P_1$, so 9 at $T = 6$.

- **Activation noise grows toward the input.** Across the 72 positions with $m \ge 1$ in the generic runs, the relative noise is $0.47\,\sigma\sqrt{m}$ to within 4.5%. It is identical for gains 0.8, 1 and 1.25, as expected for $W = \rho Q$ with $Q$ orthogonal.
- **Weight-gradient noise does not grow.** Every position sits at $1.00\,\sigma$ (0.99 to 1.01).
- **Both together** give $0.99\,\sigma$ at $C_2$ rising to $1.74\,\sigma$ at $P_1$ for $T = 6$.

**The looped block, controlled for depth.** For each case the table compares the shared gradient's noise with the norm-weighted mean of its per-pass terms' noise, which is what an ordinary layer at the loop's average depth would show. Noise on all backward outputs.

| Loop | $T$ | $r$ | Shared, $\sigma$ units | Per-pass weighted mean | Ratio |
|---|---|---|---|---|---|
| Generic, gain 1 | 3 | 0.985 | 0.96 | 1.30 | 0.74 |
| Generic, gain 1 | 6 | 0.951 | 0.98 | 1.42 | 0.69 |
| Aligned, $s = 0.1$ | 3 | 0.128 | 8.15 | 1.96 | 4.17 |
| Aligned, $s = 0.1$ | 6 | 0.114 | 11.35 | 2.64 | 4.29 |
| Aligned, $s = 0.01$ | 3 | 0.015 | 66.48 | 1.95 | 34.03 |
| Aligned, $s = 0.01$ | 6 | 0.020 | 63.18 | 2.64 | 23.89 |

With weight-gradient noise only, the ratio matches the independent-noise formula with $\nu$ equal to the per-pass noise, a ratio of $1/(r\sqrt{T})$. It is 0.59 at $T = 3$ and 0.43 at $T = 6$ for the generic loop, against 0.586 and 0.429 from the formula. With activation noise only, the shared gradient is noisier than the independent formula predicts ($0.76\,\sigma$ against $0.48\,\sigma$ at $T = 3$), because noise injected after the loop reaches every pass and is shared between the terms.

![Relative gradient noise by depth](../artifacts/toy_precision/fig2_noise_by_depth.png)

So the toy reproduces "noise grows toward the input" when the noise enters the activation gradients and propagates, and not when it enters only the weight-gradient reductions. A generic looped block is quieter than its depth predicts, by averaging over passes. It becomes noisier only when $r < 1/\sqrt{T}$, and much noisier when $r$ is near 0. In the aligned loops the single positions are also noisier than in the generic ones (3.67 against 1.74 at $P_1$). The gradient signal there occupies half of the 16 dimensions, while the injected noise fills all of them.

## What the toy shows and what it implies for the real model

The toy shows the following, for a linear, normal, matrix-valued loop with $d = 16$.

- Sharing affects precision and noise mainly through the cancellation ratio $r$ of the per-pass sum. The error is roughly per-term error over $r$, and independent noise scales as $1/(r\sqrt{T})$.
- $r$ does not depend on the per-pass gain. It is near 1 for loops close to the identity, about $1/\sqrt{T}$ for loops with spread phases and random error directions, and near 0 only under a specific alignment.
- Being near the solution costs far more precision than looping does, in shared and unshared stacks alike.
- Noise that propagates through activation gradients grows as $\sqrt{m}$ toward the input. Noise local to weight-gradient reductions does not.

For Inkling 2 Mini it implies little without measurement.

- **Rounding is deterministic.** Rounding error alone gives the same wrong answer every time. Note 17's 7.9% difference between two identical computations needs a source that varies between runs, such as a reduction whose order changes. Looping can only rescale such noise in the summed gradient, by about $1/(r\sqrt{T})$ when the per-pass noise is independent and by up to about $1/r$ when it is shared between passes. It cannot create it.
- **Growth toward the input fits propagating noise.** In the toy, only noise that enters the activation gradients makes a profile that rises toward the input. That fits note 17's profile, but the toy injects noise at every operation, while the real model is exact in layers 20 to 23. The toy has nothing to say about why those layers are exact.
- **The loop was not noisier than its depth in note 17.** The toy says a strongly cancelling loop would be. So note 17's loop numbers are consistent with $r$ not being small for the LoRA $B$ gradient at initialisation. They do not show it, because the real per-pass terms and the expected depth profile were not measured.
- **The real loop has structure the toy lacks.** It has residual connections, nonlinearities, normalisation, attention, the gated-message passes of note 03, and LoRA factors in place of a full matrix. Residual connections keep each layer close to the identity, which the derivation says favours $r$ near 1. That is a reading, not a test.
- **What would test it.** The per-pass gradient terms of a looped layer, from a local copy of a looped block, give $r$ directly. Fitting $c\sqrt{m}$ to note 17's per-layer differences would show whether its profile is consistent with independent noise at every backward operation.

The toy did not test non-normal $W$, nonlinear or residual layers, the gated-message loop, gradients with respect to the LoRA factors, accumulation of the shared gradient in a wider format than the layer's, and fp16 loss scaling.

"""Finite precision and backward noise in the looped linear toy model (note 20).

Model. A linear stack in d = 16 dimensions with a batch of n = 64 inputs X:
    prelude P_2 P_1, a loop block W applied T times, coda C_2 C_1,
    F = C_2 C_1 W^T P_2 P_1 X,   L = 0.5 * ||F - Y||_F^2  (sum loss, no 1/n).
"Shared" ties the T loop positions to one W. "Unshared tied" uses T separate parameters that hold
the same values, so its forward pass and its per-pass gradients g_t are identical to the shared
model's terms and only the final sum differs. "Unshared indep" draws T different matrices of the
same gain and rotation angle. The note 03 scalar chain is the case d = 1.

Loop weight: W = rho * U blockdiag(R(theta k / 8), k = 1..8) U^T with U random orthogonal, so
W is normal with every eigenvalue of modulus rho and eigenphases spread over [0, theta].
Prelude and coda are random orthogonal.

Parts
  A  precision: gradients in bf16, fp16, fp32 (round to the format after every op, every op
     computed exactly in float64 first) against float64, at five operating points and T in
     {1, 2, 3, 6}. Weights, inputs and targets are bf16-representable, so all formats see the
     same numbers and only the arithmetic differs. float64 itself is checked once with mpmath.
  B  cancellation: sweep theta, measure r = ||sum_t g_t|| / sum_t ||g_t|| and the rounding error
     of the shared gradient; plus the hand-checkable 2x2 instance of the note.
  C  noise: in float64, multiply every backward output by (1 + sigma*xi), xi ~ N(0,1),
     sigma = 1e-3, and measure the relative gradient noise of every parameter by depth.

Outputs: artifacts/toy_precision/{precision,cancellation,noise,worked,mpmath_check}.json and two
figures. Runtime about a minute on a laptop CPU. Seeded.
"""
import json
import time
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent.parent / "artifacts" / "toy_precision"
OUT.mkdir(parents=True, exist_ok=True)

D, N, LP, LC = 16, 64, 2, 2
TS = (1, 2, 3, 6)
SEEDS = 8
SIGMA = 1e-3
NOISE_DRAWS = 200
UNIT = {"bf16": 2.0**-8, "fp16": 2.0**-11, "fp32": 2.0**-24}

# ---------------------------------------------------------------------------------------------
# rounding


def rnd(x, fmt):
    if fmt == "fp64":
        return x
    if fmt == "fp32":
        return x.astype(np.float32).astype(np.float64)
    if fmt == "fp16":
        return x.astype(np.float16).astype(np.float64)
    if fmt == "bf16":  # round to nearest even on the top 16 bits of float32
        b = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
        b = (b + np.uint32(0x7FFF) + ((b >> np.uint32(16)) & np.uint32(1))) & np.uint32(0xFFFF0000)
        return b.view(np.float32).astype(np.float64)
    raise ValueError(fmt)


# ---------------------------------------------------------------------------------------------
# model


def rand_orth(rng, d=D):
    q, r = np.linalg.qr(rng.standard_normal((d, d)))
    return q * np.sign(np.diag(r))


def loop_weight(rng, rho, theta, d=D):
    U = rand_orth(rng, d)
    B = np.zeros((d, d))
    for k in range(d // 2):
        a = theta * (k + 1) / (d // 2)
        B[2 * k:2 * k + 2, 2 * k:2 * k + 2] = [[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]
    return rho * U @ B @ U.T


def build(seed, T, rho, theta, point="init", resid=1e-3):
    """Returns layer matrices in forward order, their position labels, X, Y, and the matrices
    of an independent unshared stack."""
    rng = np.random.default_rng(seed)
    pre = [rand_orth(rng) for _ in range(LP)]
    W = loop_weight(rng, rho, theta)
    coda = [rand_orth(rng) for _ in range(LC)]
    W_ind = [loop_weight(rng, rho, theta) for _ in range(T)]
    X = rng.standard_normal((D, N))
    bf = lambda m: rnd(m, "bf16")
    pre, W, coda, W_ind, X = [bf(m) for m in pre], bf(W), [bf(m) for m in coda], [bf(m) for m in W_ind], bf(X)
    Ms = pre + [W] * T + coda
    labels = [f"P{i+1}" for i in range(LP)] + [f"W{t+1}" for t in range(T)] + [f"C{i+1}" for i in range(LC)]
    Ms_ind = pre + W_ind + coda
    Q = rand_orth(rng)
    Nz = rng.standard_normal((D, N))

    def target(Mlist):
        F = X
        for M in Mlist:
            F = M @ F
        if point == "near_solution":  # residual of relative size resid
            return bf(F + resid * np.linalg.norm(F) / np.linalg.norm(Nz) * Nz)
        if point == "random_error":  # output error independent of the model, |E| = |F|
            return bf(F - np.linalg.norm(F) / np.linalg.norm(Nz) * Nz)
        # "init": random orthogonal teacher at the output scale, so the error is of order |F|
        return bf(Q @ X * (np.linalg.norm(F) / np.linalg.norm(X)))

    return Ms, labels, X, target(Ms), Ms_ind, target(Ms_ind)


def build_aligned(seed, T, rho, phi, round_inputs=True):
    """Loop weight W = rho * U blockdiag(I_8, R(phi) x 4) U^T. The loop input lies in the rotating
    half and the gradient arriving at the loop output lies in the identity half, so every
    eigen-pair the gradient touches has phase gap +-phi and r = |sin(T phi/2) / (T sin(phi/2))|."""
    rng = np.random.default_rng(seed)
    pre = [rand_orth(rng) for _ in range(LP)]
    coda = [rand_orth(rng) for _ in range(LC)]
    U = rand_orth(rng)
    B = np.eye(D)
    for k in range(D // 4):
        i = D // 2 + 2 * k
        B[i:i + 2, i:i + 2] = [[np.cos(phi), -np.sin(phi)], [np.sin(phi), np.cos(phi)]]
    W = rho * U @ B @ U.T
    P = pre[1] @ pre[0]
    C = coda[1] @ coda[0]
    X = P.T @ U[:, D // 2:] @ rng.standard_normal((D // 2, N))
    Ms = pre + [W] * T + coda
    F = X
    for M in Ms:
        F = M @ F
    A = C @ U[:, :D // 2] @ rng.standard_normal((D // 2, N))
    A *= np.linalg.norm(F) / np.linalg.norm(A)
    bf = (lambda m: rnd(m, "bf16")) if round_inputs else (lambda m: m)
    Ms = [bf(M) for M in Ms]
    return Ms, bf(X), bf(F - A)


def grads(Ms, X, Y, fmt, noise=None):
    """Forward and backward with rounding after every op. Returns the weight gradient of every
    layer position (in forward order) and the shared-W gradient accumulated in the format in
    autograd order (last pass first). noise = (rng, sigma, where) multiplies backward outputs."""
    H = [X]
    for M in Ms:
        H.append(rnd(M @ H[-1], fmt))
    E = rnd(H[-1] - Y, fmt)
    Dl = E
    g = [None] * len(Ms)
    for i in range(len(Ms) - 1, -1, -1):
        gi = rnd(Dl @ H[i].T, fmt)
        if noise is not None and noise[2] in ("all", "wgrad"):
            gi = gi * (1 + noise[1] * noise[0].standard_normal(gi.shape))
        g[i] = gi
        if i > 0:
            Dl = rnd(Ms[i].T @ Dl, fmt)
            if noise is not None and noise[2] in ("all", "act"):
                Dl = Dl * (1 + noise[1] * noise[0].standard_normal(Dl.shape))
    loop = list(range(LP, len(Ms) - LC))
    G = None
    for i in reversed(loop):
        G = g[i] if G is None else rnd(G + g[i], fmt)
    return g, G, float(0.5 * np.sum((H[-1] - Y) ** 2))


def rel(a, b):
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def rel_cat(As, Bs):
    return float(np.sqrt(sum(np.sum((a - b) ** 2) for a, b in zip(As, Bs))) / np.sqrt(sum(np.sum(b**2) for b in Bs)))


def cancel_ratio(gs):
    return float(np.linalg.norm(sum(gs)) / sum(np.linalg.norm(x) for x in gs))


def med(v):
    return float(np.median(v))


# ---------------------------------------------------------------------------------------------
# A. precision at operating points

POINTS = {
    "small_weights": dict(rho=0.5, theta=0.3, point="init"),
    "gain_0.8": dict(rho=0.8, theta=0.3, point="init"),
    "gain_1.0": dict(rho=1.0, theta=0.3, point="init"),
    "gain_1.25": dict(rho=1.25, theta=0.3, point="init"),
    "near_solution": dict(rho=1.0, theta=0.3, point="near_solution"),
}


def part_a():
    rows = []
    for pname, kw in POINTS.items():
        for T in TS:
            acc = {f: {"shared": [], "unshared_tied": [], "unshared_indep": [], "prelude_P1": [], "coda_C2": []} for f in UNIT}
            rs, loss, rel_err_E = [], [], []
            for s in range(SEEDS):
                Ms, labels, X, Y, Ms_ind, Y_ind = build(1000 * T + s, T, **kw)
                g64, G64, L = grads(Ms, X, Y, "fp64")
                gi64, _, _ = grads(Ms_ind, X, Y_ind, "fp64")
                lo = slice(LP, LP + T)
                rs.append(cancel_ratio(g64[lo]))
                loss.append(L)
                for f in UNIT:
                    gf, Gf, _ = grads(Ms, X, Y, f)
                    gif, _, _ = grads(Ms_ind, X, Y_ind, f)
                    acc[f]["shared"].append(rel(Gf, G64))
                    acc[f]["unshared_tied"].append(rel_cat(gf[lo], g64[lo]))
                    acc[f]["unshared_indep"].append(rel_cat(gif[lo], gi64[lo]))
                    acc[f]["prelude_P1"].append(rel(gf[0], g64[0]))
                    acc[f]["coda_C2"].append(rel(gf[-1], g64[-1]))
            row = dict(operating_point=pname, T=T, **kw, cancel_ratio_median=med(rs), loss_median=med(loss))
            for f in UNIT:
                for k, v in acc[f].items():
                    row[f"{f}_{k}_median"] = med(v)
                    row[f"{f}_{k}_max"] = float(np.max(v))
            rows.append(row)
    return rows


# ---------------------------------------------------------------------------------------------
# B. cancellation sweep and worked instance

THETAS = [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.25, 2.5, 2.75, 3.0, 3.14]


def dirichlet(T, delta):
    if abs(np.sin(delta / 2)) < 1e-12:
        return 1.0
    return abs(np.sin(T * delta / 2) / (T * np.sin(delta / 2)))


def measure(Ms, X, Y, T):
    g64, G64, _ = grads(Ms, X, Y, "fp64")
    lo = slice(LP, LP + T)
    out = dict(r=cancel_ratio(g64[lo]))
    for f in ("bf16", "fp32"):
        gf, Gf, _ = grads(Ms, X, Y, f)
        out[f"{f}_shared"] = rel(Gf, G64)
        out[f"{f}_terms"] = rel_cat(gf[lo], g64[lo])
    return out


def summarize(ms, **kw):
    row = dict(**kw, cancel_ratio_median=med([m["r"] for m in ms]), cancel_ratio_min=float(min(m["r"] for m in ms)))
    for f in ("bf16", "fp32"):
        row[f"{f}_shared_median"] = med([m[f"{f}_shared"] for m in ms])
        row[f"{f}_terms_median"] = med([m[f"{f}_terms"] for m in ms])
        row[f"{f}_amplification_median"] = med([m[f"{f}_shared"] / m[f"{f}_terms"] for m in ms])
    return row


ALIGN_S = [1.0, 0.5, 0.25, 0.1, 0.03, 0.01, 0.003, 0.001]


def part_b():
    # generic loops: eigenphases spread over [-theta, theta], error from a teacher or random
    generic = []
    for err in ("init", "random_error"):
        for T in (2, 3, 6):
            for th in THETAS:
                for rho in (0.8, 1.0, 1.25):
                    ms = [measure(*(lambda b: (b[0], b[2], b[3]))(build(5000 + 100 * T + s, T, rho, th, point=err)), T)
                          for s in range(SEEDS)]
                    generic.append(summarize(ms, error=err, T=T, theta=th, rho=rho))
    # aligned loops: phase gap phi = (2 pi / T)(1 - s_off), r follows the Dirichlet kernel
    aligned = []
    for T in (2, 3, 6):
        for rho in (0.8, 1.0, 1.25):
            for so in ALIGN_S:
                phi = 2 * np.pi / T * (1 - so)
                ms = [measure(*build_aligned(7000 + 100 * T + s, T, rho, phi), T) for s in range(SEEDS)]
                aligned.append(summarize(ms, T=T, rho=rho, s_off=so, phi=phi, predicted_r=dirichlet(T, phi)))
    fits = {}
    sub = [r for r in aligned if r["rho"] == 1.0]
    for f in ("bf16", "fp32"):
        x = np.log([1 / r["cancel_ratio_median"] for r in sub])
        y = np.log([r[f"{f}_shared_median"] for r in sub])
        fits[f] = dict(loglog_slope_shared_err_vs_inv_r=float(np.polyfit(x, y, 1)[0]),
                       shared_err_times_r_over_unit_median=med([r[f"{f}_shared_median"] * r["cancel_ratio_median"] / UNIT[f] for r in sub]),
                       shared_err_times_r_over_unit_min=float(min(r[f"{f}_shared_median"] * r["cancel_ratio_median"] / UNIT[f] for r in sub)),
                       shared_err_times_r_over_unit_max=float(max(r[f"{f}_shared_median"] * r["cancel_ratio_median"] / UNIT[f] for r in sub)))
    # without rounding the aligned data to bf16, r should follow the Dirichlet kernel exactly
    unrounded = []
    for T in (2, 3, 6):
        for so in (0.01, 0.001):
            phi = 2 * np.pi / T * (1 - so)
            Ms, X, Y = build_aligned(7000 + 100 * T, T, 1.0, phi, round_inputs=False)
            g64, _, _ = grads(Ms, X, Y, "fp64")
            unrounded.append(dict(T=T, s_off=so, r=cancel_ratio(g64[LP:LP + T]), predicted_r=dirichlet(T, phi)))
    rows = dict(generic=generic, aligned=aligned, aligned_unrounded_r=unrounded)
    # analytic check: 2x2 rotation by theta, a single input along e1 and error along e2 puts the
    # gradient in the off-diagonal pair, whose cancellation ratio is the Dirichlet kernel
    # |sin(T*2theta/2) / (T sin(2theta/2))| for eigenphase gap 2*theta ... checked numerically here
    checks = []
    for T in (2, 3, 6):
        for th in (0.3, np.pi / T, 2 * np.pi / (2 * T) * 0.9):
            R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
            # in the complex eigenbasis of R, a gradient from eigvec k (output side) to eigvec l
            # (input side) with phase gap 2*theta: build it from complex vectors
            v1 = np.array([1, -1j]) / np.sqrt(2)   # eigvec with eigenvalue e^{i th}
            v2 = np.conj(v1)                      # eigenvalue e^{-i th}
            gs = []
            for t in range(T):
                h = np.linalg.matrix_power(R, t) @ v2
                dl = np.linalg.matrix_power(R.T, T - 1 - t) @ v1
                gs.append(np.outer(dl, np.conj(h)))
            checks.append(dict(T=T, theta=float(th), measured=cancel_ratio(gs), dirichlet=dirichlet(T, 2 * th)))
    return rows, fits, checks


def worked():
    """2x2, T = 2, W = diag(1, w): input x = x2 e2, output error e1 (prelude and coda absent).
    g_0 = x2 E12, g_1 = w x2 E12, shared gradient = x2 (1 + w) E12."""
    w, x2 = -255 / 256, 154 / 256
    g0, g1 = x2, w * x2
    exact = g0 + g1
    out = dict(w=w, x2=x2, g0=g0, g1_exact=g1, shared_exact=exact,
               cancel_ratio=abs(exact) / (abs(g0) + abs(g1)))
    for f in ("bf16", "fp32"):
        g1f = float(rnd(np.array([g1]), f)[0])
        sf = float(rnd(np.array([g0 + g1f]), f)[0])
        out[f] = dict(g1=g1f, g1_rel_err=abs(g1f - g1) / abs(g1), shared=sf, shared_rel_err=abs(sf - exact) / abs(exact))
    # same thing through the general code path: P, C = identity, loop = diag(1, w)
    Ms = [np.diag([1.0, w])] * 2
    X = np.array([[0.0], [x2]])
    Y = np.array([[-1.0], [0.0]]) + Ms[0] @ Ms[0] @ X  # error e1 exactly
    for f in ("bf16", "fp32", "fp64"):
        H = [X]
        for M in Ms:
            H.append(rnd(M @ H[-1], f))
        E = rnd(H[-1] - Y, f)
        g1_ = rnd(E @ H[1].T, f)
        Dl = rnd(Ms[1].T @ E, f)
        g0_ = rnd(Dl @ H[0].T, f)
        out[f"codepath_{f}_shared_E12"] = float(rnd(g1_ + g0_, f)[0, 1])
    return out


def mpmath_check():
    """float64 reference against 50-digit mpmath, for a generic T = 6 loop and for the aligned
    T = 6 loop with the strongest cancellation. 16 of the 64 batch columns, to keep it quick."""
    import mpmath as mp
    mp.mp.dps = 50
    T, n, out = 6, 16, []
    cases = [("generic_theta_1.0", build(5000 + 100 * T, T, 1.0, 1.0)), ("aligned_s0.001", build_aligned(7000 + 100 * T, T, 1.0, 2 * np.pi / T * 0.999))]
    for name, b in cases:
        Ms, X, Y = (b[0], b[2], b[3]) if len(b) == 6 else b
        X, Y = X[:, :n], Y[:, :n]
        g64, G64, _ = grads(Ms, X, Y, "fp64")
        Mm = [mp.matrix(M.tolist()) for M in Ms]
        H = [mp.matrix(X.tolist())]
        for M in Mm:
            H.append(M * H[-1])
        Dl = H[-1] - mp.matrix(Y.tolist())
        G = mp.zeros(D, D)
        for i in range(len(Ms) - 1, -1, -1):
            if LP <= i < LP + T:
                G += Dl * H[i].T
            if i > 0:
                Dl = Mm[i].T * Dl
        Gm = np.array(G.tolist(), dtype=float)
        out.append(dict(case=name, T=T, columns=n, cancel_ratio=cancel_ratio(g64[LP:LP + T]), fp64_rel_err_vs_mpmath=rel(G64, Gm)))
    return out


# ---------------------------------------------------------------------------------------------
# C. backward noise by depth


def noise_case(Ms, labels, X, Y, T, where, seed):
    g64, G64, _ = grads(Ms, X, Y, "fp64")
    lo = slice(LP, LP + T)
    rng = np.random.default_rng(seed)
    dev, devG = np.zeros(len(Ms)), 0.0
    for _ in range(NOISE_DRAWS):
        gn, Gn, _ = grads(Ms, X, Y, "fp64", noise=(rng, SIGMA, where))
        dev += np.array([rel(gn[i], g64[i]) ** 2 for i in range(len(Ms))])
        devG += rel(Gn, G64) ** 2
    lev = np.sqrt(dev / NOISE_DRAWS)
    nrm = np.array([np.linalg.norm(x) for x in g64[lo]])
    return dict(r=cancel_ratio(g64[lo]), lev=lev, shared=float(np.sqrt(devG / NOISE_DRAWS)),
                # norm-weighted mean of the per-pass noise: an ordinary layer at the loop's depth
                wavg=float(np.sum(nrm * lev[lo]) / np.sum(nrm)),
                # independent-terms prediction: weighted rms over passes divided by r sqrt(T) form
                indep_pred=float(np.sqrt(np.sum((nrm * lev[lo]) ** 2)) / np.linalg.norm(G64)))


def part_c():
    rows = []
    for where in ("all", "act", "wgrad"):
        for T in TS:
            specs = [(f"generic_gain_{rho}", rho, None) for rho in (0.8, 1.0, 1.25)]
            if T > 1:
                specs += [(f"aligned_s{so}", 1.0, so) for so in (0.1, 0.01)]
            for name, rho, so in specs:
                res = []
                for s in range(2):
                    if so is None:
                        Ms, labels, X, Y, _, _ = build(9000 + 10 * T + s, T, rho, 0.3)
                    else:
                        Ms, X, Y = build_aligned(9500 + 10 * T + s, T, rho, 2 * np.pi / T * (1 - so))
                        labels = [f"P{i+1}" for i in range(LP)] + [f"W{t+1}" for t in range(T)] + [f"C{i+1}" for i in range(LC)]
                    res.append(noise_case(Ms, labels, X, Y, T, where, 77 + s))
                L = len(labels)
                lev = np.mean([x["lev"] for x in res], axis=0)
                rows.append(dict(noise_on=where, T=T, case=name, rho=rho, sigma=SIGMA, draws_per_seed=NOISE_DRAWS, seeds=2,
                                 cancel_ratio_mean=float(np.mean([x["r"] for x in res])),
                                 positions=labels, backward_ops_from_output=[L - 1 - i for i in range(L)],
                                 rel_noise_by_position={lab: float(v) for lab, v in zip(labels, lev)},
                                 shared_rel_noise=float(np.mean([x["shared"] for x in res])),
                                 passes_weighted_mean_rel_noise=float(np.mean([x["wavg"] for x in res])),
                                 independent_terms_prediction=float(np.mean([x["indep_pred"] for x in res])),
                                 shared_over_weighted_mean=float(np.mean([x["shared"] / x["wavg"] for x in res]))))
    return rows


# ---------------------------------------------------------------------------------------------
# figures


def figures(brows, crows):
    import matplotlib.pyplot as plt
    from mlstyle import figsize
    from mlstyle import mpl as ms
    ms.use("blog")
    colors = ms.color_map(["T = 2", "T = 3", "T = 6"])

    # Figure 1: bf16 error of the shared gradient against 1/r, aligned loops, gain 1
    fig, ax = plt.subplots(figsize=figsize("blog"))
    for T in (2, 3, 6):
        sub = sorted([r for r in brows["aligned"] if r["T"] == T and r["rho"] == 1.0], key=lambda r: r["cancel_ratio_median"], reverse=True)
        x = [1 / r["cancel_ratio_median"] for r in sub]
        y = [r["bf16_shared_median"] for r in sub]
        ax.plot(x, y, color=colors[f"T = {T}"], label=f"T = {T}")
        ms.dots(ax, x, y, colors[f"T = {T}"])
    xs = np.logspace(0, np.log10(max(1 / r["cancel_ratio_median"] for r in brows["aligned"] if r["rho"] == 1.0)), 50)
    ax.plot(xs, UNIT["bf16"] * xs, color="#9aa0a6", lw=1.2, zorder=0)
    ax.annotate("Unit roundoff × 1/r", (2, UNIT["bf16"] * 2), xytext=(10, -6), textcoords="offset points",
                fontsize=8.5, color="#5f6368", ha="left", va="top")
    ms.log_axis(ax, "x", [1, 3, 10, 30, 100])
    ms.log_axis(ax, "y", [0.003, 0.01, 0.03, 0.1, 0.3])
    ax.set_xlabel("Inverse cancellation ratio 1/r")
    ms.titles(ax, "bf16 error of the shared gradient scales with 1/r",
              "Medians of 8 seeds", ylabel="Relative error against float64", key=colors)
    ms.save(fig, str(OUT / "fig1_error_vs_cancellation"))
    plt.close(fig)

    # Figure 2: relative backward noise by position, T = 6, noise on every backward output
    fig, ax = plt.subplots(figsize=figsize("blog"))
    c2 = ms.color_map(["Generic loop", "Aligned loop"])
    for case, name in (("generic_gain_1.0", "Generic loop"), ("aligned_s0.01", "Aligned loop")):
        r = next(r for r in crows if r["noise_on"] == "all" and r["T"] == 6 and r["case"] == case)
        m = np.array(r["backward_ops_from_output"])
        v = np.array([r["rel_noise_by_position"][p] for p in r["positions"]]) / SIGMA
        order = np.argsort(m)
        ax.plot(m[order], v[order], color=c2[name])
        ms.dots(ax, m[order], v[order], c2[name])
        loop_m = np.mean([m[i] for i, p in enumerate(r["positions"]) if p.startswith("W")])
        ax.scatter([loop_m], [r["shared_rel_noise"] / SIGMA], marker="D", s=46, color=c2[name], edgecolor="white", linewidth=0.8, zorder=5)
        ax.annotate(f"Shared W, r = {r['cancel_ratio_mean']:.2f}", (loop_m, r["shared_rel_noise"] / SIGMA), xytext=(8, 0),
                    textcoords="offset points", fontsize=8.5, color="#3c4043", va="center")
    ms.log_axis(ax, "y", [0.5, 1, 2, 5, 10, 20, 50, 100])
    ax.set_xticks(range(0, 10))
    ax.set_xlabel("Backward ops between the output and the layer")
    ms.titles(ax, "Backward noise by depth, T = 6",
              "Dots are single positions, diamonds the shared W gradient",
              ylabel="Relative gradient noise ÷ σ", key=c2)
    ms.save(fig, str(OUT / "fig2_noise_by_depth"))
    plt.close(fig)


def main():
    t0 = time.time()
    wk = worked()
    (OUT / "worked.json").write_text(json.dumps(wk, indent=1))
    print("worked instance", json.dumps(wk, indent=1))
    arows = part_a()
    (OUT / "precision.json").write_text(json.dumps(arows, indent=1))
    print(f"A done {time.time() - t0:.0f}s")
    brows, fits, checks = part_b()
    (OUT / "cancellation.json").write_text(json.dumps(dict(rows=brows, fits=fits, dirichlet_checks=checks), indent=1))
    print(f"B done {time.time() - t0:.0f}s", fits)
    mc = mpmath_check()
    (OUT / "mpmath_check.json").write_text(json.dumps(mc, indent=1))
    print("mpmath", mc)
    crows = part_c()
    # act-only noise against sqrt(m), m = backward ops from the output (m >= 1), generic cases
    pts = [(m_, r["rel_noise_by_position"][p_] / SIGMA) for r in crows if r["noise_on"] == "act" and r["case"].startswith("generic")
           for p_, m_ in zip(r["positions"], r["backward_ops_from_output"]) if m_ >= 1]
    mm_, vv_ = np.array(pts, dtype=float).T
    c = float(np.sum(vv_ * np.sqrt(mm_)) / np.sum(mm_))
    fit = dict(model="rel_noise = c * sigma * sqrt(m)", c=c, max_abs_rel_deviation=float(np.max(np.abs(vv_ / (c * np.sqrt(mm_)) - 1))), points=len(pts))
    print("act sqrt fit", fit)
    (OUT / "noise.json").write_text(json.dumps(dict(rows=crows, act_only_sqrt_fit=fit), indent=1))
    print(f"C done {time.time() - t0:.0f}s")
    figures(brows, crows)
    print(f"total {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()

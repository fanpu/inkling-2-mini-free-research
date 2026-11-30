"""Numerical conditioning of the LoRA B matrices, from existing adapter_stats*.json files.

Offline only. No Tinker calls. For every run and export step whose rows carry `B_sv`
(the r = 8 singular values of B, stored by train_lib.adapter_stats for attention modules only),
compute per tensor

    p_i = sigma_i^2 / sum_j sigma_j^2
    effective rank   erank = exp(-sum_i p_i log p_i)      (1 = rank one, 8 = flat spectrum)
    top share        top   = p_1 = sigma_1^2 / sum_j sigma_j^2

and aggregate (plain mean over tensors) by layer, by module and block, and by block, where
the blocks are prelude (layers 0-5), loop (6-17) and coda (18-23).

Outputs: artifacts/conditioning/tables.json and two figures in the same folder.
Run with .venv/bin/python scripts/17_adapter_conditioning.py
"""
import glob
import json
import math
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts" / "conditioning"
SOURCES = ["e2_pilot", "e2_controls", "e2_single", "e2_collapse"]
BLOCKS = {"prelude": range(0, 6), "loop": range(6, 18), "coda": range(18, 24)}


def block_of(layer):
    for b, rng in BLOCKS.items():
        if layer in rng:
            return b
    return None


def tensor_metrics(sv):
    s2 = np.asarray(sv, dtype=float) ** 2
    tot = s2.sum()
    if tot <= 0:
        return None
    p = s2 / tot
    nz = p[p > 0]
    h = -(nz * np.log(nz)).sum()
    return {"erank": float(math.exp(h)), "top": float(p.max()),
            "log10_cond": float(math.log10(sv[0] / sv[-1])) if sv[-1] > 0 else None}


def mean_sd(xs):
    xs = [x for x in xs if x is not None]
    if not xs:
        return None
    a = np.asarray(xs)
    return {"mean": float(a.mean()), "sd": float(a.std(ddof=1)) if len(a) > 1 else None, "n": len(a)}


def step_of(path: Path, d: dict):
    m = re.search(r"adapter_stats_step(\d+)\.json$", path.name)
    if m:
        return int(m[1])
    return d.get("step")


def analyse(path: Path):
    d = json.loads(path.read_text())
    rows = [r for r in d["rows"] if "B_sv" in r and r["layer"] is not None]
    if not rows:
        return None
    per = []
    for r in rows:
        m = tensor_metrics(r["B_sv"])
        if m is None:
            continue
        per.append({"layer": r["layer"], "module": r["module"], "block": block_of(r["layer"]),
                    "B_fro": r["B_fro"], **m})
    if not per:
        return None  # all-zero B, e.g. step 0
    out = {"n_tensors": len(per), "per_tensor": per}
    out["by_layer"] = {L: {q: mean_sd([x[q] for x in per if x["layer"] == L])["mean"]
                           for q in ("erank", "top", "log10_cond")}
                       for L in sorted({x["layer"] for x in per})}
    out["by_block"] = {b: {q: mean_sd([x[q] for x in per if x["block"] == b]) for q in ("erank", "top", "log10_cond")}
                       for b in BLOCKS}
    mods = sorted({x["module"] for x in per})
    out["by_module_block"] = {m: {b: {q: mean_sd([x[q] for x in per if x["module"] == m and x["block"] == b])["mean"]
                                      for q in ("erank", "top")} for b in BLOCKS} for m in mods}
    out["by_module"] = {m: {q: mean_sd([x[q] for x in per if x["module"] == m])["mean"] for q in ("erank", "top")}
                        for m in mods}
    # loop minus each unlooped block, per module, then averaged over modules
    for other in ("prelude", "coda"):
        diffs = {q: [out["by_module_block"][m]["loop"][q] - out["by_module_block"][m][other][q] for m in mods]
                 for q in ("erank", "top")}
        out[f"loop_minus_{other}"] = {q: float(np.mean(v)) for q, v in diffs.items()}
        out[f"loop_minus_{other}_modules_positive"] = {q: int(sum(x > 0 for x in v)) for q, v in diffs.items()}
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    runs, missing = {}, []
    for src in SOURCES:
        for f in sorted(glob.glob(str(ROOT / "artifacts" / src / "*" / "adapter_stats*.json"))):
            p = Path(f)
            run = f"{src}/{p.parent.name}"
            d = json.loads(p.read_text())
            st = step_of(p, d)
            has_sv = any("B_sv" in r for r in d["rows"])
            if not has_sv:
                missing.append({"run": run, "file": p.name, "step": st})
                continue
            res = analyse(p)
            if res is None:
                continue  # B is zero (step 0)
            runs.setdefault(run, {})[str(st)] = res

    # compact summary: block means for every run and step
    summary = {run: {st: {b: {q: v["by_block"][b][q]["mean"] for q in ("erank", "top", "log10_cond")} for b in BLOCKS}
                     | {"loop_minus_prelude": v["loop_minus_prelude"], "loop_minus_coda": v["loop_minus_coda"]}
                     for st, v in sorted(steps.items(), key=lambda kv: int(kv[0]))}
               for run, steps in runs.items()}
    tables = {"definition": {"p_i": "sigma_i^2 / sum_j sigma_j^2", "erank": "exp(-sum p_i log p_i)",
                             "top": "p_1", "log10_cond": "log10(sigma_1 / sigma_8)", "aggregate": "plain mean over tensors",
                             "blocks": {b: [r.start, r.stop - 1] for b, r in BLOCKS.items()},
                             "modules_with_B_sv": "attention only (train_lib stores B_sv for attn.* modules)"},
              "missing_B_sv": missing, "summary": summary, "runs": runs}
    (OUT / "tables.json").write_text(json.dumps(tables, indent=1))
    print(f"wrote {OUT / 'tables.json'}: {len(runs)} runs, {len(missing)} files without B_sv")
    for m in missing:
        print("  no B_sv:", m)
    for run, steps in summary.items():
        for st, v in steps.items():
            print(f"{run:45s} {st:>4s}  erank P {v['prelude']['erank']:.3f} L {v['loop']['erank']:.3f} "
                  f"C {v['coda']['erank']:.3f}   top P {v['prelude']['top']:.3f} L {v['loop']['top']:.3f} "
                  f"C {v['coda']['top']:.3f}")
    figures(runs)


def figures(runs):
    import matplotlib.pyplot as plt
    from mlstyle import figsize
    from mlstyle import mpl as ms

    ms.use("blog")
    # Figure 1: mean effective rank by layer, single-condition runs at step 100 and the SGD pilot
    sel = {"k = 2, seed 0": ("e2_single/sgd_k2_s0", "100"), "k = 2, seed 1": ("e2_single/sgd_k2_s1", "100"),
           "k = 4, seed 0": ("e2_single/sgd_k4_s0", "100"), "k = 4, seed 1": ("e2_single/sgd_k4_s1", "100"),
           "Mixed k pilot, step 150": ("e2_pilot/sgd_lreff2.9e-4", "150")}
    styles = ms.styles(list(sel))
    fig, ax = plt.subplots(figsize=figsize("blog"))
    ax.axvspan(5.5, 17.5, color="#16181d", alpha=0.06, lw=0)
    for name, (run, st) in sel.items():
        bl = runs[run][st]["by_layer"]
        L = sorted(int(k) for k in bl)
        ax.plot(L, [bl[k]["erank"] for k in L], label=name, **styles[name])
    ax.set_xlabel("Layer (shaded: looped layers 6 to 17)")
    ms.titles(ax, "Effective rank of attention B by layer at step 100", "Mean over the 6 attention modules of each layer",
              ylabel="Effective rank of B")
    ms.end_labels(ax)
    ms.save(fig, str(OUT / "erank_by_layer"))
    plt.close(fig)

    # Figure 2: block means across steps for the two long k = 4 runs, plus replay arms at step 200
    blocks_c = ms.color_map(["Prelude 0 to 5", "Loop 6 to 17", "Coda 18 to 23"])
    fig, axes = plt.subplots(1, 2, figsize=figsize("blog_wide", ncols=2), sharey=True)
    for ax, run, title in ((axes[0], "e2_single/sgd_k4_s0_long", "Seed 0 (collapsed at step 184)"),
                           (axes[1], "e2_single/sgd_k4_s1_long", "Seed 1 (no collapse)")):
        steps = sorted(int(s) for s in runs[run])
        for b, name in zip(BLOCKS, blocks_c):
            ax.plot(steps, [runs[run][str(s)]["by_block"][b]["erank"]["mean"] for s in steps],
                    color=blocks_c[name], label=name, marker="o", ms=4)
        if run.endswith("s0_long"):
            for arm in ("A_replay", "A_replay2", "B_clip150", "B_clip1500", "C_halflr", "D_data2"):
                v = runs[f"e2_collapse/{arm}"]["200"]["by_block"]
                for b, name in zip(BLOCKS, blocks_c):
                    ax.scatter([206], [v[b]["erank"]["mean"]], s=14, color=blocks_c[name],
                               edgecolor="white", lw=0.6, zorder=3)
        ax.set_xlabel("Step")
        sub = "Small dots: the six replays from step 150 (note 14)" if ax is axes[0] else " "
        ms.titles(ax, title, sub, ylabel="Effective rank of attention B" if ax is axes[0] else None)
    ms.end_labels(axes[1])
    ms.fig_titles(fig, "Effective rank of attention B by block across training")
    ms.save(fig, str(OUT / "erank_trajectory"))
    plt.close(fig)


if __name__ == "__main__":
    main()

"""Where does an adapter trained on mixed hop counts (k = 2, 3, 4) put its weight inside the loop,
compared with single-k adapters? Middle share M is the share of the looped squared B norm in layers
10 to 13 (note 12). Note 22's mixed run used data seed 24, whose first batch is an outlier (note 24),
so its M (0.467 to 0.475) is unestablished. D-032 asks for at least two ordinary data seeds.

  train d2 | train d3
           Mixed k = 2, 3, 4, the SGD-mode settings of note 22 (AdamW eps 1e4, lr 2.9, so effective
           rate 2.9e-4, rank 8, LoRA seed 0, batch 32, weight decay 0, grad_clip_norm 1500), data
           seed 2 or 3 (first-update S 0.945 and 0.940 in note 24, both ordinary). Up to 250 steps,
           stopping at the first eval where k = 2, 3 and 4 are all at least 28/30 (above 0.92).
           Evals at 50, 100, 125, ..., 250 on the fixed seed-2026 sets. Adapter stats after step 1
           (D-032 check), after step 150 and at the final step. Each 371 MB adapter file is deleted
           as soon as its stats are computed (train_lib). States at eval points have a 24 h TTL.
  ttl      Sets a 30-day TTL on the final saved state of each run here and on the step-150 state of
           note 23's data-seed-1 clipped mixed run, which already met the stopping rule at step 150.
           Writes artifacts/mixed_k_placement/saved_states.json.
  analyze  Collects M, S, total B norm and accuracy for every SGD-mode mixed-k adapter at rate 2.9e-4
           and the single-k references. Writes artifacts/mixed_k_placement/tables.json and one figure.

Usage (each part skips work already done, so a relaunch resumes):
  .venv/bin/python scripts/28_mixed_k_placement.py train d2
  .venv/bin/python scripts/28_mixed_k_placement.py train d3
  .venv/bin/python scripts/28_mixed_k_placement.py ttl
  .venv/bin/python scripts/28_mixed_k_placement.py analyze
Every Tinker call uses the free-tier model ID. One ServiceClient at a time, closed by train_lib.
"""
import importlib, json, math, sys, time, traceback
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import train_lib as tl  # noqa: E402

MODEL_ID = "thinkingmachines/Inkling-2-Mini:peft:65536:free"
assert tl.MODEL_ID == MODEL_ID, "free tier only (D-001)"
lr15 = importlib.import_module("15_single_condition_long")  # profile and S / M metrics of note 12

OUT = Path("artifacts/mixed_k_placement")
EPS, LR_EFF, STEPS = 1e4, 2.9e-4, 250
EVALS = [50, 100, 125, 150, 175, 200, 225, 250]
STOP_ACC = 0.92  # train_lib stops when every k is strictly above this, i.e. at least 28 of 30
LONG_TTL = 30 * 86400
RUNS = {"d2": ("mixk_s0_d2_clip", 2), "d3": ("mixk_s0_d3_clip", 3)}
D1CLIP = Path("artifacts/mixed_k_share/mixk_s0_d1_clip")


def cfg_for(key):
    name, ds = RUNS[key]
    return tl.Config(name=name, out_dir=OUT / name, optimizer="adamw", lr=LR_EFF * EPS, rank=8, lora_seed=0,
                     data_seed=ds, train_conds=["k2", "k3", "k4"], batch=32, steps=STEPS,
                     eval_steps=EVALS, eval_conds=["k1", "k2", "k3", "k4", "k5", "k6", "reverse"],
                     early_stop_conds=["k2", "k3", "k4"], early_stop_acc=STOP_ACC,
                     adam_eps=EPS, adam_beta1=0.9, adam_beta2=0.95, weight_decay=0.0,
                     grad_clip_norm=1500.0, max_in_flight=16, diverge_loss=None, export_steps=[1, 150],
                     export_step0=False, save_state=True)


def records(d):
    return [json.loads(l) for l in (d / "train_log.jsonl").read_text().splitlines() if l.strip()]


def done(key):
    p = OUT / RUNS[key][0] / "adapter_stats.json"
    if not p.exists():
        return False
    recs = records(OUT / RUNS[key][0])
    return any(r["type"] == "end" and r["status"] == "success" for r in recs)


def train(key):
    if done(key):
        print(f"[train] {key} done, skipping", flush=True)
        return
    cfg = cfg_for(key)
    for attempt in range(2):
        log = cfg.out_dir / "train_log.jsonl"
        resume = log.exists() and tl._last_state(log)[0] is not None
        print(f"[train] {key} attempt {attempt} resume={resume} {time.strftime('%H:%M:%S')}", flush=True)
        try:
            s = tl.run(cfg, resume=resume)
            print(f"[train] {key} finished {json.dumps(s['timing'])} stopped={s.get('stopped')}", flush=True)
            return
        except Exception:  # noqa: BLE001
            print(f"[train] {key} failed:\n{traceback.format_exc()[-2000:]}", flush=True)
            time.sleep(60)
    sys.exit(1)


def last_state(d):
    st = [r for r in records(d) if r["type"] == "state"]
    return max(st, key=lambda r: r["step"]) if st else None


def final_step(d):
    return json.loads((d / "adapter_stats.json").read_text())["step"]


def ttl():
    import tinker
    targets = {"mixk_s0_d1_clip": D1CLIP} | {RUNS[k][0]: OUT / RUNS[k][0] for k in RUNS}
    out_f = OUT / "saved_states.json"
    out = json.loads(out_f.read_text()) if out_f.exists() else {}
    rest = tinker.RestClient()
    for name, d in targets.items():
        st = last_state(d)
        fs = final_step(d) if (d / "adapter_stats.json").exists() else None
        if st is None or st["step"] != fs:
            print(f"[ttl] {name}: no saved state at the final step ({st and st['step']}, {fs})", flush=True)
            continue
        if out.get(name, {}).get("path") == st["path"]:
            print(f"[ttl] {name}: already set", flush=True)
            continue
        rest.set_checkpoint_ttl_from_tinker_path(st["path"], LONG_TTL).result()
        out[name] = {"step": st["step"], "path": st["path"], "ttl_seconds": LONG_TTL,
                     "set_at": time.strftime("%Y-%m-%d %H:%M:%S %z")}
        print(f"[ttl] {name} step {st['step']}: 30-day TTL set", flush=True)
    out_f.write_text(json.dumps(out, indent=1))


# ---------------------------------------------------------------- analysis

E2, PI, MK, MS = (Path("artifacts/e2_single"), Path("artifacts/e2_pilot"), Path("artifacts/mixed_k/mixk_s0_d24"),
                  Path("artifacts/mixed_k_share"))
# label: (run dir, stats file name, step, trained on, LoRA seed, data seed, clip, group)
ADAPTERS = {
    "mix d1 pilot @1": (PI / "sgd_lreff2.9e-4", "adapter_stats_step1.json", 1, "mix", 0, 1, 0, "mix_d1"),
    "mix d1 pilot @150": (PI / "sgd_lreff2.9e-4", "adapter_stats.json", 150, "mix", 0, 1, 0, "mix_d1"),
    "mix d1 LoRA seed 1 @1": (E2 / "sgd_mix_s1", "adapter_stats_step1.json", 1, "mix", 1, 1, 0, "mix_d1"),
    "mix d1 LoRA seed 1 @100": (E2 / "sgd_mix_s1", "adapter_stats.json", 100, "mix", 1, 1, 0, "mix_d1"),
    "mix d1 clip @150": (D1CLIP, "adapter_stats.json", 150, "mix", 0, 1, 1500, "mix_d1"),
    "mix d24 clip @150": (MK, "adapter_stats_step150.json", 150, "mix", 0, 24, 1500, "mix_d24"),
    "mix d24 clip @250": (MK, "adapter_stats.json", 250, "mix", 0, 24, 1500, "mix_d24"),
    "mix d24 no clip @1": (MS / "mixk_s0_d24_noclip", "adapter_stats_step1.json", 1, "mix", 0, 24, 0, "mix_d24"),
    "mix d24 no clip @150": (MS / "mixk_s0_d24_noclip", "adapter_stats.json", 150, "mix", 0, 24, 0, "mix_d24"),
    "k2 @1": (E2 / "sgd_k2_s0", "adapter_stats_step1.json", 1, "k2", 0, 1, 0, "k2"),
    "k2 @50": (E2 / "sgd_k2_s0_long", "adapter_stats_step50.json", 50, "k2", 0, 1, 0, "k2"),
    "k2 @150": (E2 / "sgd_k2_s0_long", "adapter_stats_step150.json", 150, "k2", 0, 1, 0, "k2"),
    "k2 @250": (E2 / "sgd_k2_s0_long", "adapter_stats.json", 250, "k2", 0, 1, 0, "k2"),
    "k4 seed 0 @1": (E2 / "sgd_k4_s0", "adapter_stats_step1.json", 1, "k4", 0, 1, 0, "k4"),
    "k4 seed 0 @50": (E2 / "sgd_k4_s0_long", "adapter_stats_step50.json", 50, "k4", 0, 1, 0, "k4"),
    "k4 seed 0 @100": (E2 / "sgd_k4_s0_long", "adapter_stats_step100.json", 100, "k4", 0, 1, 0, "k4"),
    "k4 seed 0 @150": (E2 / "sgd_k4_s0_long", "adapter_stats_step150.json", 150, "k4", 0, 1, 0, "k4"),
    "k4 seed 1 @1": (E2 / "sgd_k4_s1", "adapter_stats_step1.json", 1, "k4", 1, 1, 0, "k4"),
    "k4 seed 1 @50": (E2 / "sgd_k4_s1_long", "adapter_stats_step50.json", 50, "k4", 1, 1, 0, "k4"),
    "k4 seed 1 @100": (E2 / "sgd_k4_s1_long", "adapter_stats_step100.json", 100, "k4", 1, 1, 0, "k4"),
    "k4 seed 1 @150": (E2 / "sgd_k4_s1_long", "adapter_stats_step150.json", 150, "k4", 1, 1, 0, "k4"),
    "k4 seed 1 @250": (E2 / "sgd_k4_s1_long", "adapter_stats.json", 250, "k4", 1, 1, 0, "k4"),
}
TRAJ = {"k2": ["k2 @1", "k2 @50", "k2 @150", "k2 @250"],
        "k4 seed 0": ["k4 seed 0 @1", "k4 seed 0 @50", "k4 seed 0 @100", "k4 seed 0 @150"],
        "k4 seed 1": ["k4 seed 1 @1", "k4 seed 1 @50", "k4 seed 1 @100", "k4 seed 1 @150", "k4 seed 1 @250"]}
CONVERGED_SINGLE = ["k2 @250", "k4 seed 0 @150", "k4 seed 1 @150", "k4 seed 1 @250"]


def new_adapters():
    out = {}
    for key, (name, ds) in RUNS.items():
        d = OUT / name
        for f in sorted(d.glob("adapter_stats*.json")):
            st = json.loads(f.read_text())
            if f.name == "adapter_stats.json":
                s = st["step"]
                if st.get("reused_from"):
                    continue  # same weights as the step export
            else:
                s = int(f.stem.split("step")[1])
            out[f"mix d{ds} clip @{s}"] = (d, f.name, s, "mix", 0, ds, 1500, "mix_new")
    return out


def evals(d):
    return {r["step"]: {c: v["acc"] for c, v in r["summary"].items()} for r in records(d) if r["type"] == "eval"}


def acc_at(d, step):
    ev = evals(d)
    if step in ev:
        return ev[step], step
    if step == 1:
        return None, None
    near = [s for s in ev if s <= step]
    return (ev[max(near)], max(near)) if near else (None, None)


def placement(f):
    st = json.loads(Path(f).read_text())
    p = lr15.profile(st)
    m = lr15.metrics(p)
    tot = m["norm"] ** 2
    return {"norm": m["norm"], "S": m["S"], "M": m["10-13"], "loop_6_9": m["6-9"], "loop_14_17": m["14-17"],
            "prelude_share": sum(x * x for x in p[:6]) / tot, "profile": p}


def run_summary(d):
    recs = records(d)
    tr = {r["step"]: r for r in recs if r["type"] == "train"}
    loss = {s: r["loss_mean"] for s, r in tr.items()}
    gn = {s: (r.get("optim_metrics") or {}).get("unclipped_grad_l2:mean") for s, r in tr.items()}
    fb1 = min((s for s, v in loss.items() if v < 1), default=None)
    ends = [r for r in recs if r["type"] == "end"]
    return {"n_steps": len(loss), "first_step_below_1": fb1,
            "steps_above_2_after_first_below_1": [s for s, v in loss.items() if fb1 and s > fb1 and v > 2],
            "max_loss_after_step_50": max((v for s, v in loss.items() if s > 50), default=None),
            "grad_norm_step1": gn.get(1),
            "grad_norm_max_after_step1": max((v for s, v in gn.items() if s > 1 and v), default=None),
            "steps_with_grad_norm_above_1500": [s for s, v in sorted(gn.items()) if v and v > 1500],
            "eval": {str(s): a for s, a in sorted(evals(d).items())},
            "end": [{k: e.get(k) for k in ("status", "detail", "timing", "n_errors")} for e in ends],
            "sdk_warnings": [w for e in ends for w in e.get("sdk_warnings", [])]}


def analyze():
    A = {**ADAPTERS, **new_adapters()}
    T = {"definitions": {"S": "share of squared B norm (lm_head excluded) in layers 6 to 17",
                         "M": "share of the looped squared B norm in layers 10 to 13",
                         "norm": "total Frobenius norm of B over layers 0 to 23"},
         "adapters": {}, "runs": {}}
    for lab, (d, fn, s, cond, ls, ds, clip, grp) in A.items():
        f = d / fn
        if not f.exists():
            print(f"[analyze] missing {f}", flush=True)
            continue
        acc, acc_step = acc_at(d, s)
        T["adapters"][lab] = {"file": str(f), "run_dir": str(d), "step": s, "trained_on": cond, "lora_seed": ls,
                              "data_seed": ds, "clip": clip, "group": grp, **placement(f),
                              "acc": acc, "acc_step": acc_step,
                              "converged": bool(acc and all(acc.get(c, 0) > STOP_ACC for c in
                                                            (["k2", "k3", "k4"] if cond == "mix" else [cond])))}
    for name, d in [("pilot sgd_lreff2.9e-4", PI / "sgd_lreff2.9e-4"), ("mixk_s0_d1_clip", D1CLIP)] + \
                   [(RUNS[k][0], OUT / RUNS[k][0]) for k in RUNS]:
        if (d / "train_log.jsonl").exists():
            T["runs"][name] = run_summary(d)
    P = T["adapters"]
    conv_mix = [k for k, v in P.items() if v["trained_on"] == "mix" and v["converged"] and v["group"] != "mix_d24"
                and v["step"] >= 100]
    # keep one converged export per run: the first one that meets the rule
    first = {}
    for k in sorted(conv_mix, key=lambda k: P[k]["step"]):
        first.setdefault(P[k]["run_dir"], k)
    conv_mix_first = list(first.values())
    T["converged_mixed_ordinary"] = {k: {q: P[k][q] for q in ("data_seed", "lora_seed", "clip", "step", "norm", "S", "M")}
                                     for k in conv_mix_first}
    Ms = [P[k]["M"] for k in conv_mix_first]
    T["summary"] = {
        "converged_mixed_M": Ms, "converged_mixed_M_mean": sum(Ms) / len(Ms) if Ms else None,
        "converged_mixed_M_range": [min(Ms), max(Ms)] if Ms else None,
        "converged_mixed_norm_range": [min(P[k]["norm"] for k in conv_mix_first),
                                       max(P[k]["norm"] for k in conv_mix_first)] if Ms else None,
        "converged_single": {k: {q: P[k][q] for q in ("norm", "S", "M")} for k in CONVERGED_SINGLE},
        "mixed_minus_k2_at_250": {k: P[k]["M"] - P["k2 @250"]["M"] for k in conv_mix_first},
        "mixed_minus_k4": {f"{k} - {r}": P[k]["M"] - P[r]["M"] for k in conv_mix_first
                           for r in ("k4 seed 0 @150", "k4 seed 1 @150", "k4 seed 1 @250")},
        "mixed_M_spread_over_ordinary_runs": (max(Ms) - min(Ms)) if Ms else None,
        "k4_seed_gap_at_150": abs(P["k4 seed 1 @150"]["M"] - P["k4 seed 0 @150"]["M"]),
        "rerun_noise_M_note12": 0.056,
        "step1_mixed_new": {k: {q: P[k][q] for q in ("S", "prelude_share", "M", "norm")}
                            for k in P if P[k]["group"] == "mix_new" and P[k]["step"] == 1},
        "step1_S_range_note24_ordinary": [0.939, 0.950],
    }
    # relative position of each converged mixed M between the k = 2 value and the mean converged k = 4 value
    k4m = sum(P[r]["M"] for r in ("k4 seed 0 @150", "k4 seed 1 @150")) / 2
    T["summary"]["k4_mean_M_at_150"] = k4m
    T["summary"]["position_between_k2_and_k4"] = {k: (P[k]["M"] - P["k2 @250"]["M"]) / (k4m - P["k2 @250"]["M"])
                                                  for k in conv_mix_first}
    (OUT / "tables.json").write_text(json.dumps(T, indent=1, default=str))
    for lab, v in P.items():
        a = v["acc"] or {}
        print(f"  {lab:26s} N {v['norm']:.3f} S {v['S']:.3f} pre {v['prelude_share']:.3f} M {v['M']:.3f} "
              f"conv {v['converged']!s:5s} acc@{v['acc_step']} " + " ".join(f"{c}:{a[c]:.2f}" for c in ("k2", "k3", "k4") if c in a))
    print(json.dumps(T["summary"], indent=1))
    for k, v in T["runs"].items():
        print(k, json.dumps({q: v[q] for q in v if q not in ("eval",)}))
    plot(T)


def plot(T):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mlstyle import figsize
    from mlstyle import mpl as ms
    ms.use("blog")
    P = T["adapters"]
    labels = ["Trained on k = 2", "Trained on k = 4", "Mixed k = 2, 3, 4, ordinary data seeds",
              "Mixed k = 2, 3, 4, data seed 24"]
    col = ms.color_map(labels)
    fig, ax = plt.subplots(figsize=figsize("blog_wide", aspect=0.5))
    for run, ls in (("k2", "-"), ("k4 seed 0", "-"), ("k4 seed 1", "--")):
        keys = [k for k in TRAJ[run] if k in P and P[k]["step"] >= 50]
        c = col[labels[0] if run == "k2" else labels[1]]
        xs, ys = [P[k]["norm"] for k in keys], [P[k]["M"] for k in keys]
        ax.plot(xs, ys, color=c, ls=ls)
        ms.dots(ax, xs, ys, c)
    for grp, lab in (("mix_ordinary", labels[2]), ("mix_d24", labels[3])):
        keys = [k for k, v in P.items() if v["trained_on"] == "mix" and v["step"] >= 100
                and ((v["group"] == "mix_d24") == (grp == "mix_d24"))]
        conv = [k for k in keys if P[k]["converged"]]
        other = [k for k in keys if not P[k]["converged"]]
        c = col[lab]
        if conv:
            ax.scatter([P[k]["norm"] for k in conv], [P[k]["M"] for k in conv], s=40, color=c, zorder=5)
        if other:
            ax.scatter([P[k]["norm"] for k in other], [P[k]["M"] for k in other], s=40, facecolors="white",
                       edgecolors=c, linewidths=1.5, zorder=5)
    ax.set_xlim(0.9, 2.7)
    ax.set_xlabel("Total ‖B‖ (Frobenius, all layers)")
    ms.titles(ax, "Middle of the loop against adapter size",
              "Lines: single-k runs from step 50. Dots: mixed runs from step 100, open if k = 4 is below 28/30",
              ylabel="Share of looped ‖B‖² in layers 10 to 13",
              key={"k = 2": col[labels[0]], "k = 4, LoRA seeds 0 and 1": col[labels[1]],
                   "Mixed, data seeds 1 to 3": col[labels[2]], "Mixed, data seed 24": col[labels[3]]})
    ms.save(fig, str(OUT / "middle_share_vs_norm"))


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    what = sys.argv[1:]
    if what[:1] == ["train"]:
        train(what[1])
    elif what[:1] == ["ttl"]:
        ttl()
    elif what[:1] == ["analyze"]:
        analyze()
    else:
        sys.exit(__doc__)

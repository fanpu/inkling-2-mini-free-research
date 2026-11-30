"""Why is the looped share S of the mixed-k run of note 22 low (0.832 at step 150) when every
earlier SGD-mode adapter sits at 0.93 to 0.97? That run changed two things against the earlier
mixed runs: data seed 24 instead of 1, and gradient clipping at 1500, which scaled only the step-1
update (gradient norm 1972, factor 0.76). This script separates the two.

  train noclip   Note 22's config (mixed k = 2, 3, 4, SGD mode, LoRA seed 0, data seed 24) without
                 clipping, 150 steps. Adds an adapter export after step 1, because in SGD mode the
                 step-1 gradient is large against later ones (note 22's log: 1972 at step 1,
                 median 121 and largest 1362 over steps 2 to 250) and the step-1 profile of the first batch of data seed
                 24 can be compared with the step-1 exports of the earlier data-seed-1 runs.
  train d1clip   Note 22's config with clipping at 1500 but data seed 1 (the earlier mixed runs'
                 seed), 150 steps, one export at step 150.
  compare        artifacts/mixed_k_share/compare.json and one figure (per-layer B norm profiles).

Both runs: evals at 50, 100, 150 on the fixed seed-2026 sets (k = 1 to 6 and reverse, 30 each),
states saved at eval points (24 h TTL) for resume, adapter files deleted as soon as their stats are
computed (train_lib). Each train part skips a finished run and resumes a partial one.

Usage:
  .venv/bin/python scripts/25_mixed_k_share.py train noclip
  .venv/bin/python scripts/25_mixed_k_share.py train d1clip
  .venv/bin/python scripts/25_mixed_k_share.py compare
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

OUT = Path("artifacts/mixed_k_share")
EPS, LR_EFF, STEPS = 1e4, 2.9e-4, 150
RUNS = {  # name: (data seed, grad_clip_norm, extra export steps)
    "noclip": ("mixk_s0_d24_noclip", 24, 0.0, [1]),
    "d1clip": ("mixk_s0_d1_clip", 1, 1500.0, []),
}
LOOP = range(6, 18)


def cfg_for(key):
    name, ds, clip, exports = RUNS[key]
    return tl.Config(name=name, out_dir=OUT / name, optimizer="adamw", lr=LR_EFF * EPS, rank=8, lora_seed=0,
                     data_seed=ds, train_conds=["k2", "k3", "k4"], batch=32, steps=STEPS,
                     eval_steps=[50, 100, 150], eval_conds=["k1", "k2", "k3", "k4", "k5", "k6", "reverse"],
                     early_stop_acc=2.0, adam_eps=EPS, adam_beta1=0.9, adam_beta2=0.95, weight_decay=0.0,
                     grad_clip_norm=clip, max_in_flight=16, diverge_loss=None, export_steps=exports,
                     export_step0=False, save_state=True)


def done(key):
    p = OUT / RUNS[key][0] / "adapter_stats.json"
    return p.exists() and json.loads(p.read_text()).get("step") == STEPS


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
            print(f"[train] {key} finished {json.dumps(s['timing'])}", flush=True)
            return
        except Exception:  # noqa: BLE001
            print(f"[train] {key} failed:\n{traceback.format_exc()[-2000:]}", flush=True)
            time.sleep(60)
    sys.exit(1)


# ---------------------------------------------------------------- comparison

E2, PI, MK = Path("artifacts/e2_single"), Path("artifacts/e2_pilot"), Path("artifacts/mixed_k/mixk_s0_d24")
# label: (stats file, run config file, step)
ADAPTERS = {
    "mix d24 clip (note 22) @150": (MK / "adapter_stats_step150.json", MK / "config.json", 150),
    "mix d24 clip (note 22) @250": (MK / "adapter_stats.json", MK / "config.json", 250),
    "mix d24 no clip @1": (OUT / "mixk_s0_d24_noclip/adapter_stats_step1.json",
                           OUT / "mixk_s0_d24_noclip/config.json", 1),
    "mix d24 no clip @150": (OUT / "mixk_s0_d24_noclip/adapter_stats.json", OUT / "mixk_s0_d24_noclip/config.json", 150),
    "mix d1 clip @150": (OUT / "mixk_s0_d1_clip/adapter_stats.json", OUT / "mixk_s0_d1_clip/config.json", 150),
    "pilot mix d1 @1": (PI / "sgd_lreff2.9e-4/adapter_stats_step1.json", PI / "sgd_lreff2.9e-4/config.json", 1),
    "pilot mix d1 @150": (PI / "sgd_lreff2.9e-4/adapter_stats.json", PI / "sgd_lreff2.9e-4/config.json", 150),
    "mix seed 1 d1 @1": (E2 / "sgd_mix_s1/adapter_stats_step1.json", E2 / "sgd_mix_s1/config.json", 1),
    "mix seed 1 d1 @100": (E2 / "sgd_mix_s1/adapter_stats.json", E2 / "sgd_mix_s1/config.json", 100),
    "k2 d1 @1": (E2 / "sgd_k2_s0/adapter_stats_step1.json", E2 / "sgd_k2_s0/config.json", 1),
    "k2 d1 @250": (E2 / "sgd_k2_s0_long/adapter_stats.json", E2 / "sgd_k2_s0_long/config.json", 250),
    "k4 d1 @1": (E2 / "sgd_k4_s0/adapter_stats_step1.json", E2 / "sgd_k4_s0/config.json", 1),
    "k4 d1 @150": (E2 / "sgd_k4_s0_long/adapter_stats_step150.json", E2 / "sgd_k4_s0_long/config.json", 150),
    "k4 seed 1 d1 @1": (E2 / "sgd_k4_s1/adapter_stats_step1.json", E2 / "sgd_k4_s1/config.json", 1),
    "k4 seed 1 d1 @150": (E2 / "sgd_k4_s1_long/adapter_stats_step150.json", E2 / "sgd_k4_s1_long/config.json", 150),
    "k2 seed 1 d1 @1": (E2 / "sgd_k2_s1/adapter_stats_step1.json", E2 / "sgd_k2_s1/config.json", 1),
    "reverse d1 @1": (E2 / "sgd_rev_s0/adapter_stats_step1.json", E2 / "sgd_rev_s0/config.json", 1),
    "reverse d1 @100": (E2 / "sgd_rev_s0/adapter_stats.json", E2 / "sgd_rev_s0/config.json", 100),
}
# reruns with identical config (rerun noise in S), from note 12: 100-step and 250-step runs at step 100
RERUNS = {"k4 seed 0": (E2 / "sgd_k4_s0/adapter_stats.json", E2 / "sgd_k4_s0_long/adapter_stats_step100.json"),
          "k4 seed 1": (E2 / "sgd_k4_s1/adapter_stats.json", E2 / "sgd_k4_s1_long/adapter_stats_step100.json")}
SEEDS = {"k2 @100": (E2 / "sgd_k2_s0/adapter_stats.json", E2 / "sgd_k2_s1/adapter_stats.json"),
         "k4 @100": (E2 / "sgd_k4_s0/adapter_stats.json", E2 / "sgd_k4_s1/adapter_stats.json"),
         "k4 @150": (E2 / "sgd_k4_s0_long/adapter_stats_step150.json", E2 / "sgd_k4_s1_long/adapter_stats_step150.json")}


def placement(f):
    st = json.loads(Path(f).read_text())
    p = lr15.profile(st)
    m = lr15.metrics(p)
    tot = m["norm"] ** 2
    by_mod = {g: v["looped_share"] for g, v in tl.summarize_stats(st)["B_fro"].items()
              if g in ("attention", "mlp_experts")}
    return {"norm": m["norm"], "S": m["S"], "M": m["10-13"], "prelude_share": sum(x * x for x in p[:6]) / tot,
            "coda_share": sum(x * x for x in p[18:]) / tot, "S_by_group": by_mod, "profile": p}


def cos(a, b):
    return sum(x * y for x, y in zip(a, b)) / math.sqrt(sum(x * x for x in a) * sum(y * y for y in b))


def train_summary(run_dir):
    recs = [json.loads(l) for l in (run_dir / "train_log.jsonl").read_text().splitlines() if l.strip()]
    tr = {r["step"]: r for r in recs if r["type"] == "train"}  # later lines win on resume
    ev = {r["step"]: {c: v["acc"] for c, v in r["summary"].items()} for r in recs if r["type"] == "eval"}
    loss = {s: r["loss_mean"] for s, r in tr.items()}
    gn = {s: (r.get("optim_metrics") or {}).get("unclipped_grad_l2:mean") for s, r in tr.items()}
    first_below1 = min((s for s, v in loss.items() if v < 1), default=None)
    return {"n_steps": len(loss), "loss_first5": [loss.get(s) for s in range(1, 6)],
            "loss_by_cond_step1": tr[1]["loss_by_cond"] if 1 in tr else None,
            "loss_steps_50_to_56": {str(s): loss.get(s) for s in range(50, 57)},
            "first_step_below_1": first_below1,
            "steps_above_2_after_first_below_1": [s for s, v in loss.items() if first_below1 and s > first_below1 and v > 2],
            "max_loss_after_step_25": max((v for s, v in loss.items() if s > 25), default=None),
            "grad_norm_step1": gn.get(1), "grad_norm_max_after_step1": max((v for s, v in gn.items() if s > 1 and v), default=None),
            "grad_norm_median_after_step1": (sorted(v for s, v in gn.items() if s > 1 and v) or [None])[
                len([v for s, v in gn.items() if s > 1 and v]) // 2],
            "eval": {str(s): ev[s] for s in sorted(ev)},
            "errors": json.loads((run_dir / "errors.json").read_text()) if (run_dir / "errors.json").exists() else [],
            "sdk_warnings": [w for r in recs if r["type"] == "end" for w in r.get("sdk_warnings", [])]}


def compare():
    T = {"adapters": {}, "configs": {}, "noise": {}, "runs": {}}
    for lab, (f, c, s) in ADAPTERS.items():
        if not f.exists():
            print(f"[compare] missing {f}", flush=True)
            continue
        cf = json.loads(c.read_text())
        T["adapters"][lab] = {"file": str(f), "step": s, **placement(f),
                              "config": {k: cf.get(k) for k in ("train_conds", "lora_seed", "data_seed", "lr", "adam_eps",
                                                                "grad_clip_norm", "rank", "batch", "steps")}}
    A = T["adapters"]
    # step-1 to later cosine of the per-layer profile, per run that has both
    pairs = [("pilot mix d1 @1", "pilot mix d1 @150"), ("mix seed 1 d1 @1", "mix seed 1 d1 @100"),
             ("k2 d1 @1", "k2 d1 @250"), ("k4 d1 @1", "k4 d1 @150"), ("k4 seed 1 d1 @1", "k4 seed 1 d1 @150"),
             ("reverse d1 @1", "reverse d1 @100"), ("mix d24 no clip @1", "mix d24 no clip @150"),
             ("mix d24 no clip @1", "mix d24 clip (note 22) @150")]
    T["profile_cosine"] = {f"{a} vs {b}": cos(A[a]["profile"], A[b]["profile"]) for a, b in pairs if a in A and b in A}
    for lab, (fa, fb) in RERUNS.items():
        a, b = placement(fa), placement(fb)
        T["noise"][f"rerun {lab} @100"] = {"S": [a["S"], b["S"]], "dS": b["S"] - a["S"],
                                           "dprelude": b["prelude_share"] - a["prelude_share"]}
    for lab, (fa, fb) in SEEDS.items():
        a, b = placement(fa), placement(fb)
        T["noise"][f"LoRA seed 0 vs 1, {lab}"] = {"S": [a["S"], b["S"]], "dS": b["S"] - a["S"],
                                                  "dprelude": b["prelude_share"] - a["prelude_share"]}
    st1 = [v["S"] for k, v in A.items() if v["step"] == 1 and "d1" in k]
    T["noise"]["step-1 S over data-seed-1 runs"] = {"min": min(st1), "max": max(st1), "n": len(st1)}
    for key, (name, *_rest) in RUNS.items():
        d = OUT / name
        if (d / "train_log.jsonl").exists():
            T["runs"][name] = train_summary(d)
    T["runs"]["mixk_s0_d24 (note 22)"] = train_summary(MK)
    T["runs"]["pilot sgd_lreff2.9e-4"] = train_summary(PI / "sgd_lreff2.9e-4")
    # gradient norm at step 1 implied by the step-1 update of unclipped data-seed-1 runs: |dB| = lr_eff |g_B|
    T["step1_grad_norm_from_update"] = {k: v["norm"] / LR_EFF for k, v in A.items()
                                        if v["step"] == 1 and v["config"]["grad_clip_norm"] == 0}
    (OUT / "compare.json").write_text(json.dumps(T, indent=1))
    for lab, v in A.items():
        print(f"  {lab:30s} ds={v['config']['data_seed']:<3} clip={v['config']['grad_clip_norm']:<6} "
              f"N {v['norm']:.3f} S {v['S']:.3f} prelude {v['prelude_share']:.3f} M {v['M']:.3f} "
              f"S attn {v['S_by_group']['attention']:.3f} S mlp {v['S_by_group']['mlp_experts']:.3f}")
    for k, v in T["profile_cosine"].items():
        print(f"  cos {k}: {v:.4f}")
    print(json.dumps(T["noise"], indent=1))
    print(json.dumps(T["step1_grad_norm_from_update"], indent=1))
    for k, v in T["runs"].items():
        print(k, json.dumps({q: v[q] for q in v if q != "eval"}), json.dumps(v["eval"]))
    plot(T)


def plot(T):
    """Per-layer share of squared B norm after step 1 and at step 150 (mixed k, LoRA seed 0)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mlstyle import figsize
    from mlstyle import mpl as ms
    ms.use("blog")
    A = T["adapters"]
    names = {"d1": "Data seed 1, no clipping", "d1c": "Data seed 1, clipping",
             "d24": "Data seed 24, no clipping", "d24c": "Data seed 24, clipping"}
    sty = ms.styles(list(names.values()))
    panels = [("After the first update", [("pilot mix d1 @1", "d1"), ("mix d24 no clip @1", "d24")]),
              ("At step 150", [("pilot mix d1 @150", "d1"), ("mix d1 clip @150", "d1c"),
                               ("mix d24 no clip @150", "d24"), ("mix d24 clip (note 22) @150", "d24c")])]
    fig, axes = plt.subplots(1, 2, figsize=figsize("blog_wide"), sharey=True)
    for n, (ax, (ttl, rows)) in enumerate(zip(axes, panels)):
        ax.axvspan(5.5, 17.5, color="#16181d", alpha=0.06, lw=0)
        key = {}
        for k, tag in rows:
            if k not in A:
                continue
            p = A[k]["profile"]
            tot = sum(x * x for x in p)
            st = dict(sty[names[tag]])
            if "d24" in tag:
                st["ls"] = "--"
            ax.plot(range(24), [x * x / tot for x in p], lw=1.8, **st)
            key[names[tag]] = st["color"]
        ax.set_xlabel("Layer (shaded: looped layers 6 to 17)")
        ms.titles(ax, ttl, ylabel="Share of squared ‖B‖" if n == 0 else None, key=key if n == 1 else None)
    ms.fig_titles(fig, "Where the mixed-k adapter puts its weight, by data seed and clipping")
    ms.save(fig, str(OUT / "layer_share"))


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    what = sys.argv[1:]
    if what[:1] == ["train"]:
        train(what[1])
    elif what[:1] == ["compare"]:
        compare()
    else:
        sys.exit(__doc__)

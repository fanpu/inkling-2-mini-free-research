"""Replay the late collapse of sgd_k4_s0_long (loss 5.65 at step 184 after a 1.00 eval at step 150).

Every arm starts from the step-150 Tinker state of artifacts/e2_single/sgd_k4_s0_long (weights and
optimizer state, loaded with create_training_client_from_state_with_optimizer as train_lib's resume
does, via Config.init_state) and trains steps 151 to 200. Base settings are those of
scripts/15_single_condition_long.py (k=4 only, AdamW eps 1e4, lr 2.9 so lr_eff = lr/eps = 2.9e-4,
beta1 0.9, beta2 0.95, weight decay 0, rank 8, batch 32, data seed 1). Each arm writes to its own
fresh directory, evaluates once at step 200 on k4, k1 and reverse, and exports the adapter once at
the end. No state is saved (a failed arm is rerun from the step-150 state).

Arms:
  A_replay      exact replay (same data seed, same settings)
  B_clip1500    grad_clip_norm 1500, about the global gradient norm of the first k=4 step
  B_clip150     grad_clip_norm 150, a tenth of that (a guess, see notes/14)
  C_halflr      lr 1.45 (lr_eff 1.45e-4), eps still 1e4
  D_data2       data seed 2 for steps 151 to 200
  A_replay2     a second exact replay, added once A_replay had diverged from the original run

The clip values come from the step-1 adapters of the 100-step k=4 runs. In SGD mode (eps 1e4,
|g| << eps) the first Adam step is Delta B = -(lr/eps) g, so ||g_1|| = ||B_1|| / 2.9e-4
(`clip_reference` below prints it).

Usage (one Tinker client at a time; `run` does the arms in order and skips finished ones):
  .venv/bin/python scripts/16_collapse_replay.py run [arm ...]
  .venv/bin/python scripts/16_collapse_replay.py analyze
Outputs: artifacts/e2_collapse/<arm>/, artifacts/e2_collapse/replay_tables.json,
         artifacts/e2_collapse/layer_ratio_collapse.png
"""
import json, math, sys, time, traceback
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import train_lib as tl  # noqa: E402

MODEL_ID = "thinkingmachines/Inkling-2-Mini:peft:65536:free"
assert tl.MODEL_ID == MODEL_ID, "free tier only (D-001)"
SRC = Path("artifacts/e2_single/sgd_k4_s0_long")
OUT = Path("artifacts/e2_collapse")
EPS, LR_EFF, START, END = 1e4, 2.9e-4, 150, 200
ARMS = {
    "A_replay": {},
    "B_clip1500": {"grad_clip_norm": 1500.0},
    "B_clip150": {"grad_clip_norm": 150.0},
    "C_halflr": {"lr": 0.5 * LR_EFF * EPS},
    "D_data2": {"data_seed": 2},
    "A_replay2": {},  # added after A_replay diverged from the original: a second exact replay
}
COLLAPSE_LOSS = 2.0


def src_records():
    return [json.loads(l) for l in (SRC / "train_log.jsonl").read_text().splitlines() if l.strip()]


def state_150():
    st = [r for r in src_records() if r["type"] == "state" and r["step"] == START]
    assert len(st) == 1, st
    return st[0]["path"]


def cfg_for(arm):
    base = dict(name=f"collapse_{arm}", out_dir=OUT / arm, optimizer="adamw", lr=LR_EFF * EPS, rank=8,
                lora_seed=0, data_seed=1, train_conds=["k4"], batch=32, steps=END, eval_steps=[END],
                eval_conds=["k1", "k4", "reverse"], early_stop_acc=2.0, adam_eps=EPS, adam_beta1=0.9,
                adam_beta2=0.95, weight_decay=0.0, grad_clip_norm=0.0, max_in_flight=16, diverge_loss=None,
                export_steps=[], export_step0=False, save_state=False,
                init_state=state_150(), init_step=START)
    base.update(ARMS[arm])
    return tl.Config(**base)


def done(arm):
    p = OUT / arm / "adapter_stats.json"
    return p.exists() and json.loads(p.read_text()).get("step") == END


def run_arm(arm):
    if done(arm):
        print(f"[replay] {arm} done, skipping", flush=True)
        return
    cfg = cfg_for(arm)
    for attempt in range(2):
        print(f"[replay] {arm} attempt {attempt} {time.strftime('%H:%M:%S')}", flush=True)
        try:
            s = tl.run(cfg, resume=False)  # always from the step-150 state, log rewritten
            print(f"[replay] {arm} finished {json.dumps(s['timing'])}", flush=True)
            return
        except Exception:  # noqa: BLE001
            print(f"[replay] {arm} failed:\n{traceback.format_exc()[-2000:]}", flush=True)
            time.sleep(60)
    sys.exit(1)


# ---------------------------------------------------------------- analysis

def clip_reference():
    out = {}
    for r in ("sgd_k4_s0", "sgd_k4_s1"):
        st = json.loads((Path("artifacts/e2_single") / r / "adapter_stats_step1.json").read_text())
        cfg = json.loads((Path("artifacts/e2_single") / r / "config.json").read_text())
        b1 = math.sqrt(sum(x["B_fro"] ** 2 for x in st["rows"]))
        lr_eff = cfg["lr"] / cfg["adam_eps"]
        u_max = max(x["B_absmax"] for x in st["rows"]) / cfg["lr"]
        recs = [json.loads(l) for l in (Path("artifacts/e2_single") / r / "train_log.jsonl").read_text().splitlines()]
        l1 = [x for x in recs if x["type"] == "train" and x["step"] == 1][0]
        out[r] = {"B1_norm": b1, "lr_eff": lr_eff, "grad_norm_step1": b1 / lr_eff, "u_max": u_max,
                  "loss_sum_step1": l1["metrics"]["loss:sum"]}
    return out


def profile(stats, key="B_fro", pred=lambda m: True):
    p = [0.0] * 24
    for r in stats["rows"]:
        if r["layer"] is not None and pred(r["module"]):
            p[r["layer"]] += r[key] ** 2
    return [math.sqrt(x) for x in p]


def metrics(stats):
    sq = [x * x for x in profile(stats)]
    tot, lsq = sum(sq), sum(sq[i] for i in tl.LOOP)
    return {"norm": math.sqrt(tot), "S": lsq / tot, "M": sum(sq[i] for i in range(10, 14)) / lsq}


def losses(recs):
    return {r["step"]: r["loss_mean"] for r in recs if r["type"] == "train"}


def layer_ratios(s150, s200):
    """Per-layer, per-module-group and per-module ratio of B norm, step 200 over step 150."""
    groups = {"All modules": lambda m: True, "Attention": lambda m: m.startswith("attn"),
              "MLP experts": lambda m: m.startswith("mlp")}
    mods = sorted({r["module"] for r in s150["rows"] if r["layer"] is not None})
    out = {"per_layer": {}, "looped_vs_unlooped": {}, "per_module_total": {}}
    for g, pred in {**groups, **{m: (lambda mm, m=m: mm == m) for m in mods}}.items():
        a, b = profile(s150, pred=pred), profile(s200, pred=pred)
        out["per_layer"][g] = [y / x if x > 0 else None for x, y in zip(a, b)]
        loop = [i for i in range(24) if i in tl.LOOP]
        unl = [i for i in range(24) if i not in tl.LOOP]
        n = lambda p, idx: math.sqrt(sum(p[i] ** 2 for i in idx))  # noqa: E731
        out["looped_vs_unlooped"][g] = {"looped": n(b, loop) / n(a, loop), "unlooped": n(b, unl) / n(a, unl),
                                        "prelude_0_5": n(b, range(6)) / n(a, range(6)),
                                        "coda_18_23": n(b, range(18, 24)) / n(a, range(18, 24)),
                                        "all": n(b, range(24)) / n(a, range(24))}
        out["per_module_total"][g] = {"norm150": n(a, range(24)), "norm200": n(b, range(24))}
    lm = [r for r in s150["rows"] if r["layer"] is None]
    lm2 = [r for r in s200["rows"] if r["layer"] is None]
    out["lm_head"] = [{"module": x["module"], "norm150": x["B_fro"], "norm200": y["B_fro"]} for x, y in zip(lm, lm2)]
    # where the growth went: share of the added squared norm by layer
    a, b = profile(s150), profile(s200)
    add = [y * y - x * x for x, y in zip(a, b)]
    out["share_of_added_sq_norm"] = [v / sum(add) for v in add]
    out["share_sq_norm_150"] = [x * x / sum(v * v for v in a) for x in a]
    out["share_sq_norm_200"] = [y * y / sum(v * v for v in b) for y in b]
    return out


def analyze():
    OUT.mkdir(parents=True, exist_ok=True)
    res = {"clip_reference": clip_reference(), "arms": {}}
    orig = losses(src_records())
    s150 = json.loads((SRC / "adapter_stats_step150.json").read_text())
    s200 = json.loads((SRC / "adapter_stats_step200.json").read_text())
    ev = {r["step"]: r["summary"] for r in src_records() if r["type"] == "eval"}

    def row(L, final_stats, evsum):
        w = {s: v for s, v in L.items() if START < s <= END}
        hi = [s for s, v in sorted(w.items()) if v > COLLAPSE_LOSS]
        return {"collapsed": bool(hi), "first_step_loss_above_2": hi[0] if hi else None,
                "max_loss": max(w.values()) if w else None,
                "max_loss_step": max(w, key=w.get) if w else None,
                "loss_mean_196_200": sum(w.get(s, float("nan")) for s in range(196, 201)) / 5,
                "acc_200": {c: evsum[c]["acc"] for c in ("k1", "k4", "reverse") if c in evsum} if evsum else None,
                **({"final": metrics(final_stats)} if final_stats else {}), "n_steps": len(w),
                "losses": w}

    res["original"] = row(orig, s200, ev.get(END))
    res["original"]["at_150"] = metrics(s150)
    for arm in ARMS:
        d = OUT / arm
        if not done(arm):
            continue
        recs = [json.loads(l) for l in (d / "train_log.jsonl").read_text().splitlines() if l.strip()]
        fin = json.loads((d / "adapter_stats.json").read_text())
        evs = {r["step"]: r["summary"] for r in recs if r["type"] == "eval"}
        r = row(losses(recs), fin, evs.get(END))
        L = r["losses"]
        same = [s for s in L if s in orig]
        dif = [abs(L[s] - orig[s]) for s in same]
        r["vs_original"] = {"max_abs_loss_diff": max(dif), "steps_compared": len(same),
                            "max_abs_loss_diff_151_183": max(abs(L[s] - orig[s]) for s in same if s <= 183),
                            "first_step_rel_diff_above_1pct": next(
                                (s for s in sorted(same) if abs(L[s] - orig[s]) > 0.01 * max(orig[s], 1e-3)), None),
                            "loss_151": (L.get(151), orig.get(151))}
        r["layer_ratio_cosine_with_original"] = None
        if r["collapsed"]:
            ra = layer_ratios(s150, fin)["per_layer"]["All modules"]
            ro = layer_ratios(s150, s200)["per_layer"]["All modules"]
            r["layer_ratio_cosine_with_original"] = (sum(x * y for x, y in zip(ra, ro)) /
                                                     math.sqrt(sum(x * x for x in ra) * sum(y * y for y in ro)))
        r["errors"] = json.loads((d / "errors.json").read_text()) if (d / "errors.json").exists() else []
        r["sdk_warnings"] = [w for x in recs if x["type"] == "end" for w in x.get("sdk_warnings", [])]
        r["resume_from"] = [x.get("resume_from") for x in recs if x["type"] == "start"]
        res["arms"][arm] = r
    res["collapse_layers"] = layer_ratios(s150, s200)

    print("clip reference:", json.dumps(res["clip_reference"]))
    f = lambda x: "-" if x is None else (f"{x:.3f}" if isinstance(x, float) else str(x))  # noqa: E731
    print("arm | collapsed | first >2 | max loss@step | acc200 k4 k1 rev | ||B|| S M | max|dloss| vs orig")
    for n, r in [("original", res["original"]), *res["arms"].items()]:
        a = r["acc_200"] or {}
        print(f"  {n:11s} {r['collapsed']!s:5s} {f(r['first_step_loss_above_2']):>4s} "
              f"{f(r['max_loss'])}@{r['max_loss_step']} | {f(a.get('k4'))} {f(a.get('k1'))} {f(a.get('reverse'))} | "
              f"{f(r['final']['norm'])} {f(r['final']['S'])} {f(r['final']['M'])}"
              + (f" | {f(r['vs_original']['max_abs_loss_diff'])} (151-183 {f(r['vs_original']['max_abs_loss_diff_151_183'])}, "
                 f"first >1% at {r['vs_original']['first_step_rel_diff_above_1pct']}, cos {f(r['layer_ratio_cosine_with_original'])})"
                 if "vs_original" in r else ""))
    c = res["collapse_layers"]
    print("collapse ratio 200/150, looped vs unlooped:")
    for g, v in c["looped_vs_unlooped"].items():
        print(f"  {g:16s} looped {v['looped']:.2f} unlooped {v['unlooped']:.2f} prelude {v['prelude_0_5']:.2f} coda {v['coda_18_23']:.2f} all {v['all']:.2f}  "
              f"norm {c['per_module_total'][g]['norm150']:.3f} -> {c['per_module_total'][g]['norm200']:.3f}")
    print("  per layer (all):", " ".join(f"{i}:{x:.2f}" for i, x in enumerate(c["per_layer"]["All modules"])))
    print("  share of added sq norm:", " ".join(f"{i}:{x:.3f}" for i, x in enumerate(c["share_of_added_sq_norm"])))
    print("  lm_head:", c["lm_head"])
    (OUT / "replay_tables.json").write_text(json.dumps(res, indent=1))
    plot(c)


def plot(c):
    import matplotlib.pyplot as plt
    from mlstyle import figsize
    from mlstyle import mpl as ms
    ms.use("blog")
    names = ["All modules", "Attention", "MLP experts"]
    col = ms.color_map(names)
    fig, ax = plt.subplots(figsize=figsize("blog"))
    ax.axvspan(5.5, 17.5, color="#16181d", alpha=0.06, lw=0)
    ax.text(11.5, 0.2, "Looped layers 6 to 17", transform=ax.get_xaxis_transform(), ha="center", va="bottom",
            fontsize=8, color="#5b5f6a")
    for n in names:
        ax.plot(range(24), c["per_layer"][n], color=col[n], label=n)
    ms.ref_line(ax, 1.0, "No change")
    ms.titles(ax, "Growth of the adapter from step 150 to step 200",
              ylabel="‖B‖ at step 200 ÷ ‖B‖ at step 150")
    ax.set_xlabel("Layer")
    ms.end_labels(ax)
    ms.save(fig, str(OUT / "layer_ratio_collapse"))


def main():
    cmd = sys.argv[1]
    if cmd == "run":
        arms = sys.argv[2:] or list(ARMS)
        for a in arms:
            assert a in ARMS, a
            run_arm(a)
    elif cmd == "analyze":
        analyze()


if __name__ == "__main__":
    main()

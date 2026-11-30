"""Single-condition SGD-mode runs extended to 250 steps (checks the k = 4 middle-of-loop shift
of note 12 at convergence and at matched total B norm).

Same config as scripts/13_e2_single_condition.py (AdamW eps 1e4, lr_eff 2.9e-4, rank 8, batch 32,
data seed 1, weight decay 0, early stop off) except 250 steps, evals at 0, 50, 100, 150, 200, 250,
adapter exports after steps 50, 100, 150, 200 (export_steps) and the final export at 250. No
step-0 export (the step-0 adapter of the 100-step runs has the same LoRA seed). The 100-step runs
in artifacts/e2_single/sgd_k*_s* are left untouched.

Runs (fresh directories under artifacts/e2_single/):
  sgd_k4_s0_long   train k=4 only, LoRA seed 0
  sgd_k4_s1_long   train k=4 only, LoRA seed 1
  sgd_k2_s0_long   train k=2 only, LoRA seed 0

Usage (one run per process; skips a finished run, resumes a partial one from its saved state):
  .venv/bin/python scripts/15_single_condition_long.py run sgd_k4_s0_long
  .venv/bin/python scripts/15_single_condition_long.py analyze
Outputs: artifacts/e2_single/long_tables.json, artifacts/e2_single/middle_share_vs_norm.png
"""
import json, math, sys, time, traceback
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import train_lib as tl  # noqa: E402

MODEL_ID = "thinkingmachines/Inkling-2-Mini:peft:65536:free"
assert tl.MODEL_ID == MODEL_ID, "free tier only (D-001)"
OUT = Path("artifacts/e2_single")
EPS, LR_EFF, STEPS = 1e4, 2.9e-4, 250
EXPORTS = [50, 100, 150, 200]  # plus the final export at STEPS
EVALS = [0, 50, 100, 150, 200, 250]
RUNS = {"sgd_k4_s0_long": (["k4"], 0), "sgd_k4_s1_long": (["k4"], 1), "sgd_k2_s0_long": (["k2"], 0)}
SHORT = {"sgd_k2_s0": (["k2"], 0), "sgd_k2_s1": (["k2"], 1), "sgd_k4_s0": (["k4"], 0), "sgd_k4_s1": (["k4"], 1)}
THIRDS = {"6-9": range(6, 10), "10-13": range(10, 14), "14-17": range(14, 18)}


def cfg_for(name):
    conds, seed = RUNS[name]
    return tl.Config(name=name, out_dir=OUT / name, optimizer="adamw", lr=LR_EFF * EPS, rank=8,
                     lora_seed=seed, data_seed=1, train_conds=conds, batch=32, steps=STEPS,
                     eval_steps=EVALS, early_stop_acc=2.0, adam_eps=EPS, adam_beta1=0.9, adam_beta2=0.95,
                     weight_decay=0.0, max_in_flight=16, diverge_loss=None, export_steps=EXPORTS,
                     export_step0=False, save_state=True)


def done(name):
    p = OUT / name / "adapter_stats.json"
    return p.exists() and json.loads(p.read_text()).get("step") == STEPS


def run_one(name):
    if done(name):
        print(f"[long] {name} done, skipping", flush=True)
        return
    cfg = cfg_for(name)
    for attempt in range(2):
        log = OUT / name / "train_log.jsonl"
        resume = log.exists() and tl._last_state(log)[0] is not None
        print(f"[long] {name} attempt {attempt} resume={resume} {time.strftime('%H:%M:%S')}", flush=True)
        try:
            s = tl.run(cfg, resume=resume)
            print(f"[long] {name} finished {json.dumps(s['timing'])}", flush=True)
            return
        except Exception:  # noqa: BLE001
            print(f"[long] {name} failed:\n{traceback.format_exc()[-2000:]}", flush=True)
            time.sleep(60)
    sys.exit(1)


# ---------------------------------------------------------------- analysis

def profile(stats):
    """24-layer B norm profile (sqrt of summed squared Frobenius norms over modules), lm_head excluded."""
    p = [0.0] * 24
    for r in stats["rows"]:
        if r["layer"] is not None:
            p[r["layer"]] += r["B_fro"] ** 2
    return [math.sqrt(x) for x in p]


def metrics(p):
    sq = [x * x for x in p]
    tot, lsq = sum(sq), sum(sq[i] for i in tl.LOOP)
    return {"norm": math.sqrt(tot), "S": lsq / tot,
            **{t: sum(sq[i] for i in r) / lsq for t, r in THIRDS.items()}}


def load_run(name, final_step):
    d = OUT / name
    recs = [json.loads(l) for l in (d / "train_log.jsonl").read_text().splitlines() if l.strip()]
    ev = {r["step"]: r["summary"] for r in recs if r["type"] == "eval"}  # later lines win on resume
    loss = {r["step"]: r["loss_mean"] for r in recs if r["type"] == "train"}
    cond = RUNS.get(name, SHORT.get(name))[0][0]
    files = {s: d / f"adapter_stats_step{s}.json" for s in (1, *EXPORTS)}
    files[final_step] = d / "adapter_stats.json"
    out = {}
    for s, f in sorted(files.items()):
        if not f.exists():
            continue
        st = json.loads(f.read_text())
        if f.name == "adapter_stats.json":
            assert st["step"] == final_step, (name, st["step"])
        m = metrics(profile(st))
        m["acc"] = ev[s][cond]["acc"] if s in ev else None
        # Blow-up flag: once train loss has dropped below 1, a later step at or before s with loss
        # above ln 26 (chance) marks this export as post blow-up.
        first_low = min((t for t, v in loss.items() if v < 1.0), default=None)
        bad = [t for t, v in loss.items() if first_low is not None and first_low < t <= s and v > math.log(26)]
        m["blown_up"] = bool(bad)
        m["first_blowup_step"] = min(bad) if bad else None
        m["max_loss_to_step"] = max(v for t, v in loss.items() if t <= s) if s > 1 else None
        out[s] = m
    errs = d / "errors.json"
    ends = [r for r in recs if r["type"] == "end"]
    return {"cond": cond, "steps": out, "errors": json.loads(errs.read_text()) if errs.exists() else [],
            "sdk_warnings": [w for r in ends for w in r.get("sdk_warnings", [])]}


def analyze():
    res = {"runs": {}}
    for n in RUNS:
        if done(n):
            res["runs"][n] = load_run(n, STEPS)
    for n in SHORT:
        res["runs"][n] = load_run(n, 100)
    R = res["runs"]
    f3 = lambda x: "  -  " if x is None else f"{x:.3f}"  # noqa: E731
    print("run step | ||B|| S | loop 6-9 10-13 14-17 | acc(own k)")
    for n, r in R.items():
        for s, m in r["steps"].items():
            print(f"  {n:15s} {s:3d} | {m['norm']:.3f} {m['S']:.3f} | {m['6-9']:.3f} {m['10-13']:.3f} "
                  f"{m['14-17']:.3f} | {f3(m['acc'])}" + (f" | blown up at {m['first_blowup_step']}"
                                                          if m["blown_up"] else ""))

    def diff(a, sa, b, sb):
        ma, mb = R[a]["steps"][sa], R[b]["steps"][sb]
        return {"a": f"{a}@{sa}", "b": f"{b}@{sb}", "norm_a": ma["norm"], "norm_b": mb["norm"],
                **{k: ma[k] - mb[k] for k in ("S", "6-9", "10-13", "14-17")}}
    comps = {}
    long_k4 = [n for n in ("sgd_k4_s0_long", "sgd_k4_s1_long") if n in R]
    if "sgd_k2_s0_long" in R:
        k2 = R["sgd_k2_s0_long"]["steps"]
        stable = lambda st: [s for s in st if s >= 50 and not st[s]["blown_up"]]  # noqa: E731
        conv = lambda st: max((s for s in stable(st) if (st[s]["acc"] or 0) >= 0.9), default=None)  # noqa: E731
        for a in long_k4:
            comps[f"final: {a} - k2_s0_long"] = diff(a, STEPS, "sgd_k2_s0_long", STEPS)
            # converged: last export with own-condition accuracy >= 0.9 and no blow-up before it
            ca, c2 = conv(R[a]["steps"]), conv(k2)
            if ca and c2:
                comps[f"converged: {a} - k2_s0_long"] = diff(a, ca, "sgd_k2_s0_long", c2)
            # matched norm: over pairs of stable exported steps (>= 50) pick the closest total B norm
            pairs = [(abs(R[a]["steps"][s4]["norm"] - k2[s2]["norm"]), s4, s2)
                     for s4 in stable(R[a]["steps"]) for s2 in stable(k2)]
            if pairs:
                _, s4, s2 = min(pairs)
                comps[f"matched norm: {a} - k2_s0_long"] = diff(a, s4, "sgd_k2_s0_long", s2)
    if len(long_k4) == 2:
        for s in R[long_k4[0]]["steps"]:
            if s in R[long_k4[1]]["steps"]:
                comps[f"seed: k4_s1_long - k4_s0_long @{s}"] = diff(long_k4[1], s, long_k4[0], s)
    comps["seed: k2_s1 - k2_s0 @100"] = diff("sgd_k2_s1", 100, "sgd_k2_s0", 100)
    for n in RUNS:  # reproducibility: long run at step 100 against the 100-step run
        sn = n.replace("_long", "")
        if n in R and 100 in R[n]["steps"]:
            comps[f"rerun: {n}@100 - {sn}@100"] = diff(n, 100, sn, 100)
    res["comparisons"] = comps
    print("comparison | norm a, b | dS d(6-9) d(10-13) d(14-17)")
    for k, c in comps.items():
        print(f"  {k:44s} {c['norm_a']:.3f} {c['norm_b']:.3f} | {c['S']:+.4f} {c['6-9']:+.3f} "
              f"{c['10-13']:+.3f} {c['14-17']:+.3f}")
    for n, r in R.items():
        if n in RUNS and (r["errors"] or r["sdk_warnings"]):
            print(f"  errors/warnings {n}: {len(r['errors'])} errors, warnings {json.dumps(r['sdk_warnings'])[:400]}")
    (OUT / "long_tables.json").write_text(json.dumps(res, indent=1, default=str))
    plot(R)


def plot(R):
    import matplotlib.pyplot as plt
    from mlstyle import figsize
    from mlstyle import mpl as ms
    ms.use("blog")
    # Same colour names as the figures of script 13, so k = 2 and k = 4 keep their colours.
    col = ms.color_map(["Trained on k = 2", "Trained on k = 4", "Trained on reverse", "Trained on k = 2, 3, 4"])
    fig, ax = plt.subplots(figsize=figsize("blog"))
    lab = {"sgd_k4_s0_long": "k = 4, seed 0", "sgd_k4_s1_long": "k = 4, seed 1", "sgd_k2_s0_long": "k = 2, seed 0"}
    for n, name in lab.items():
        if n not in R:
            continue
        st = R[n]["steps"]
        good = [s for s in st if not st[s]["blown_up"]]
        bad = [s for s in st if st[s]["blown_up"]]
        c = col["Trained on k = 4" if "k4" in n else "Trained on k = 2"]
        xs, ys = [st[s]["norm"] for s in good], [st[s]["10-13"] for s in good]
        ax.plot(xs, ys, color=c, ls="--" if "_s1" in n else "-", label=name)
        ms.dots(ax, xs, ys, c)
        if bad:  # exports after the train loss blew up: dotted line, open markers
            bx = [xs[-1]] + [st[s]["norm"] for s in bad]
            by = [ys[-1]] + [st[s]["10-13"] for s in bad]
            ax.plot(bx, by, color=c, ls=":", lw=1.2)
            ax.scatter(bx[1:], by[1:], s=28, facecolors="white", edgecolors=c, linewidths=1.4, zorder=5)
    ms.log_axis(ax, "x", [1, 1.5, 2, 3, 5], fmt=lambda v, _: f"{v:g}")
    ms.titles(ax, "Middle third of the loop against adapter size",
              "Exports after steps 50 to 250. Open circles follow a loss blow-up at step 184",
              ylabel="Share of looped ‖B‖² in layers 10 to 13")
    ax.set_xlabel("Total ‖B‖ (Frobenius, all layers, log scale)")
    ax.set_ylim(0.43, 0.665)  # room under the k = 2 points for its name
    ms.end_labels(ax)
    ms.save(fig, str(OUT / "middle_share_vs_norm"))


def main():
    cmd = sys.argv[1]
    if cmd == "run":
        assert sys.argv[2] in RUNS, sys.argv[2]
        run_one(sys.argv[2])
    elif cmd == "analyze":
        analyze()


if __name__ == "__main__":
    main()

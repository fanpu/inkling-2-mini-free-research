"""Repeat the late-collapse replay of note 14 with 4 replicas per arm, from the regenerated step-150 state.

Note 14 replayed steps 151 to 200 with one run per arm from the step-150 state of sgd_k4_s0_long,
which has since expired. Note 17 retrained that configuration and saved a new step-150 state
(REGEN below). Every run here loads that state with optimizer (Config.init_state, as note 14) and
trains steps 151 to 250 on k=4 only. Base settings are the original ones (AdamW eps 1e4, lr 2.9 so
lr_eff = 2.9e-4, beta1 0.9, beta2 0.95, weight decay 0, rank 8, LoRA seed 0, batch 32, data seed 1).
Each run evaluates k4 once at step 250 (30 examples). No adapter export, no state saves.

Arms (4 replicas each, run interleaved exact, clip, half, exact, clip, half, ...):
  exact   original settings
  clip    grad_clip_norm 1500
  half    lr 1.45 (lr_eff 1.45e-4), eps still 1e4

Usage (one Tinker client at a time; finished runs are skipped, so relaunch to continue):
  .venv/bin/python scripts/20_collapse_replay2.py run [--max-minutes M] [run ...]
  .venv/bin/python scripts/20_collapse_replay2.py analyze
`--max-minutes` stops starting new runs once that much wall time has passed (to stay under the
2 hour limit of a background job). A killed run is rerun from the step-150 state.
Outputs: artifacts/e2_collapse2/<run>/, artifacts/e2_collapse2/tables.json,
         artifacts/e2_collapse2/loss_by_arm.png
"""
import json, statistics, sys, time, traceback
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import train_lib as tl  # noqa: E402

MODEL_ID = "thinkingmachines/Inkling-2-Mini:peft:65536:free"
assert tl.MODEL_ID == MODEL_ID, "free tier only (D-001)"
REGEN = "tinker://138b7104-a35d-5c26-8ee2-b89d87c4b041:train:0/weights/det_regen_s150-s150"
REGEN_DIR = Path("artifacts/train_determinism/regen_s150")
ORIG_DIR = Path("artifacts/e2_single/sgd_k4_s0_long")
OUT = Path("artifacts/e2_collapse2")
EPS, LR_EFF, START, END = 1e4, 2.9e-4, 150, 250
ARMS = {"exact": {}, "clip": {"grad_clip_norm": 1500.0}, "half": {"lr": 0.5 * LR_EFF * EPS}}
N_REP = 4
RUNS = [f"{a}_r{i}" for i in range(N_REP) for a in ARMS]  # interleaved
COLLAPSE_LOSS, SPIKE_LOSS = 2.0, 0.1


def arm_of(run):
    return run.rsplit("_r", 1)[0]


def cfg_for(run):
    base = dict(name=f"collapse2_{run}", out_dir=OUT / run, optimizer="adamw", lr=LR_EFF * EPS, rank=8,
                lora_seed=0, data_seed=1, train_conds=["k4"], batch=32, steps=END, eval_steps=[END],
                eval_conds=["k4"], eval_n=30, early_stop_acc=2.0, adam_eps=EPS, adam_beta1=0.9,
                adam_beta2=0.95, weight_decay=0.0, grad_clip_norm=0.0, max_in_flight=16, diverge_loss=None,
                export_steps=[], export_step0=False, save_state=False, final_export=False,
                init_state=REGEN, init_step=START)
    base.update(ARMS[arm_of(run)])
    return tl.Config(**base)


def records(d):
    p = d / "train_log.jsonl"
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p.exists() else []


def done(run):
    recs = records(OUT / run)
    ends = [r for r in recs if r["type"] == "end"]
    return bool(ends) and ends[-1]["status"] == "success" and (OUT / run / f"eval_{END:05d}.json").exists()


def run_one(run):
    cfg = cfg_for(run)
    for attempt in range(2):
        print(f"[replay2] {run} attempt {attempt} {time.strftime('%H:%M:%S')}", flush=True)
        try:
            s = tl.run(cfg, resume=False)  # always from the step-150 state, log rewritten
            print(f"[replay2] {run} finished {json.dumps(s['timing'])}", flush=True)
            return
        except Exception:  # noqa: BLE001
            print(f"[replay2] {run} failed:\n{traceback.format_exc()[-2000:]}", flush=True)
            time.sleep(60)
    sys.exit(1)


# ---------------------------------------------------------------- analysis

def losses(recs):
    return {r["step"]: r["loss_mean"] for r in recs if r["type"] == "train"}


def row(L, lo, hi):
    w = {s: v for s, v in L.items() if lo < s <= hi}
    above = [s for s, v in sorted(w.items()) if v > COLLAPSE_LOSS]
    mx = max(w, key=w.get) if w else None
    return {"n_steps": len(w), "first_step_loss_above_2": above[0] if above else None,
            "n_steps_loss_above_2": len(above),
            "lasting_collapse": bool(w) and w[max(w)] > COLLAPSE_LOSS,
            "final_loss": w[max(w)] if w else None,
            "max_loss": w[mx] if w else None, "max_loss_step": mx,
            "n_steps_loss_above_0.1": sum(v > SPIKE_LOSS for v in w.values()),
            "median_loss": statistics.median(w.values()) if w else None, "losses": w}


def analyze():
    OUT.mkdir(parents=True, exist_ok=True)
    res = {"settings": {"state": REGEN, "start": START, "end": END, "arms": ARMS, "runs": RUNS}, "runs": {}}
    for run in RUNS:
        d = OUT / run
        if not done(run):
            continue
        recs = records(d)
        r = row(losses(recs), START, END)
        ev = [x for x in recs if x["type"] == "eval" and x["step"] == END]
        r["k4_acc_250"] = ev[-1]["summary"]["k4"]["acc"]
        r["arm"] = arm_of(run)
        r["loss_151"] = r["losses"].get(151)
        r["n_errors"] = len(json.loads((d / "errors.json").read_text())) if (d / "errors.json").exists() else 0
        r["sdk_warnings"] = [w for x in recs if x["type"] == "end" for w in x.get("sdk_warnings", [])]
        r["wall_seconds"] = [x["timing"]["wall_seconds"] for x in recs if x["type"] == "end"][-1]
        r["started"] = [x for x in recs if x["type"] == "start"][-1].get("resume_from")
        res["runs"][run] = r
    res["arms"] = {}
    for a in ARMS:
        rs = [r for r in res["runs"].values() if r["arm"] == a]
        if not rs:
            continue
        sp = [r["n_steps_loss_above_0.1"] for r in rs]
        res["arms"][a] = {"n_runs": len(rs), "n_above_2": sum(r["first_step_loss_above_2"] is not None for r in rs),
                          "n_lasting": sum(r["lasting_collapse"] for r in rs),
                          "spikes_mean": sum(sp) / len(sp), "spikes_min": min(sp), "spikes_max": max(sp),
                          "median_loss_range": [min(r["median_loss"] for r in rs), max(r["median_loss"] for r in rs)],
                          "max_loss_range": [min(r["max_loss"] for r in rs), max(r["max_loss"] for r in rs)],
                          "k4_acc_250": [r["k4_acc_250"] for r in rs]}
    # every run sees the same batches (data seed 1): how many runs spike at each step
    per_step = {s: sum(r["losses"].get(s, 0.0) > SPIKE_LOSS for r in res["runs"].values())
                for s in range(START + 1, END + 1)}
    # one-sided 95% upper bound on the per-run chance of going above loss 2 when k of n runs did
    # (exact binomial; for k = 0 it is 1 - 0.05^(1/n))
    for a, v in res["arms"].items():
        if v["n_above_2"] == 0:
            v["p_above_2_upper95_if_0_of_n"] = 1 - 0.05 ** (1 / v["n_runs"])
    for r in res["runs"].values():
        r["n_steps_loss_above_0.1_151_200"] = sum(v > SPIKE_LOSS for s, v in r["losses"].items() if s <= 200)
        r["max_loss_151_200"] = max(v for s, v in r["losses"].items() if s <= 200)
    # note 14's runs over the same window (steps 151 to 200), from their saved losses
    n14 = json.loads(Path("artifacts/e2_collapse/replay_tables.json").read_text())
    res["note14_151_200"] = {n: {"n_steps_loss_above_0.1": sum(v > SPIKE_LOSS for v in r["losses"].values()),
                                 "max_loss": r["max_loss"], "n_steps": len(r["losses"])}
                             for n, r in [("original", n14["original"]), *n14["arms"].items()]}
    res["runs_above_0.1_by_step"] = {s: n for s, n in per_step.items() if n}
    # context: the state itself (steps 101 to 150 of the regenerated run) and the original run
    reg, orig = losses(records(REGEN_DIR)), losses(records(ORIG_DIR))
    ctx = {"regen_101_150": row(reg, 100, 150), "original_101_150": row(orig, 100, 150),
           "original_151_250": row(orig, 150, 250)}
    for v in ctx.values():
        v.pop("losses")
    res["context"] = ctx
    (OUT / "tables.json").write_text(json.dumps(res, indent=1))

    f = lambda x: "-" if x is None else (f"{x:.3f}" if isinstance(x, float) else str(x))  # noqa: E731
    print("run | first>2 | lasting | max@step | n>0.1 | median | k4@250 | loss151 | errors | wall")
    for n, r in res["runs"].items():
        print(f"  {n:9s} {f(r['first_step_loss_above_2']):>4s} {r['lasting_collapse']!s:5s} "
              f"{f(r['max_loss'])}@{r['max_loss_step']} {r['n_steps_loss_above_0.1']:3d} {r['median_loss']:.4f} "
              f"{f(r['k4_acc_250'])} {r['loss_151']!r} {r['n_errors']} {r['wall_seconds']:.0f}s")
    for a, v in res["arms"].items():
        print(f"  arm {a}: {json.dumps(v)}")
    print("  151-200 spikes:", {n: (r["n_steps_loss_above_0.1_151_200"], round(r["max_loss_151_200"], 3))
                                for n, r in res["runs"].items()})
    print("  note 14, 151-200:", json.dumps(res["note14_151_200"]))
    print("  runs above 0.1 by step:", res["runs_above_0.1_by_step"])
    for k, v in ctx.items():
        print(f"  {k}: {json.dumps(v)}")
    if res["runs"]:
        plot(res)


def plot(res):
    import matplotlib.pyplot as plt
    from mlstyle import figsize
    from mlstyle import mpl as ms
    ms.use("blog")
    names = {"exact": "Original settings", "clip": "Gradient clip at 1500", "half": "Half learning rate"}
    col = ms.color_map(list(names.values()))
    fig, axs = plt.subplots(3, N_REP, figsize=figsize("blog_wide", aspect=0.75, nrows=3, ncols=N_REP),
                            sharex=True, sharey=True, squeeze=False)
    for i, a in enumerate(ARMS):
        for j in range(N_REP):
            ax = axs[i][j]
            r = res["runs"].get(f"{a}_r{j}")
            ax.axhline(COLLAPSE_LOSS, color="#c3c7cd", lw=0.8, zorder=0)
            ax.axhline(SPIKE_LOSS, color="#c3c7cd", lw=0.8, ls=(0, (3, 2)), zorder=0)
            if r:
                L = sorted((int(s), v) for s, v in r["losses"].items())
                ax.plot([s for s, _ in L], [v for _, v in L], color=col[names[a]], lw=1.0)
            ax.set_yscale("log")
            ax.set_ylim(1e-4, 20)
            ms.log_axis(ax, "y", [1e-4, 1e-2, 1, 10], fmt=lambda x, _=None: f"{x:g}")
            ax.set_xlim(START, END)
            ax.set_xticks([150, 200, 250])
            if j == 0:
                ax.annotate(names[a], (0, 1), xycoords="axes fraction", xytext=(0, 5), textcoords="offset points",
                            fontsize=9, fontweight="bold", va="bottom", annotation_clip=False)
            if i == 0 and j == N_REP - 1:
                ax.annotate("Loss 2", (1, COLLAPSE_LOSS), xycoords=("axes fraction", "data"), xytext=(-3, 3),
                            textcoords="offset points", ha="right", va="bottom", fontsize=8, color="#5b5f6a")
                ax.annotate("Loss 0.1", (1, SPIKE_LOSS), xycoords=("axes fraction", "data"), xytext=(-3, 3),
                            textcoords="offset points", ha="right", va="bottom", fontsize=8, color="#5b5f6a")
        axs[i][0].set_ylabel("Train loss")
    for ax in axs[-1]:
        ax.set_xlabel("Step")
    ms.fig_titles(fig, "No run went above loss 2 in steps 151 to 250, four runs per setting")
    ms.save(fig, str(OUT / "loss_by_arm"))


def main():
    cmd = sys.argv[1]
    if cmd == "run":
        args, max_min = sys.argv[2:], None
        if "--max-minutes" in args:
            k = args.index("--max-minutes")
            max_min = float(args[k + 1])
            args = args[:k] + args[k + 2:]
        runs = args or RUNS
        t0 = time.time()
        for r in runs:
            assert r in RUNS, r
            if done(r):
                print(f"[replay2] {r} done, skipping", flush=True)
                continue
            if max_min is not None and time.time() - t0 > max_min * 60:
                print(f"[replay2] {max_min} min passed, not starting {r}; relaunch to continue", flush=True)
                return
            run_one(r)
        print("[replay2] all requested runs done", flush=True)
    elif cmd == "analyze":
        analyze()


if __name__ == "__main__":
    main()

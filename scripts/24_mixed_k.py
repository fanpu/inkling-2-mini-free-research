"""Mixed hop-count training: does an adapter trained on k = 2, 3, 4 read k from the prompt, and
where does it put its weight compared with the single-k adapters of notes 12 and 15?

  train    One SGD-mode run with the settings of sgd_k4_s0_long (scripts/15): AdamW eps 1e4,
           lr 2.9 (effective rate 2.9e-4), rank 8, LoRA seed 0, batch 32, weight decay 0, plus
           grad_clip_norm 1500 (D-029). Each batch is the harness's equal mix of k = 2, 3, 4
           (10 or 11 of each, the extra examples rotating by step). New data seed 24, so training
           seeds are 24_000_000 + step. 250 steps, early stop off, evals at 0, 50, 100, 150, 200,
           250 on the fixed seed-2026 eval sets (30 per condition, k = 1 to 6 and reverse).
           States are saved at every eval point for resume. Those at 150 and 250 get a 30-day TTL,
           the others the default 24 h. Adapter stats are exported after step 150 and at 250; each
           safetensors file is deleted as soon as its stats are computed (train_lib).
  sample   Error modes on 200 fresh examples per k = 1..6 (generator seed 24024), scored from the
           step-250 state with the code and exclusions of scripts/23_error_modes.py.
  analyze  artifacts/mixed_k/tables.json and two figures.

Usage (each part skips work already done, so a relaunch resumes):
  .venv/bin/python scripts/24_mixed_k.py train
  .venv/bin/python scripts/24_mixed_k.py sample
  .venv/bin/python scripts/24_mixed_k.py analyze
Every Tinker call uses the free-tier model ID. One ServiceClient at a time, closed at the end.
"""
import importlib, json, math, sys, time, traceback
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import train_lib as tl  # noqa: E402
import task_pointer as tp  # noqa: E402

MODEL_ID = "thinkingmachines/Inkling-2-Mini:peft:65536:free"
assert tl.MODEL_ID == MODEL_ID and tp.MODEL_ID == MODEL_ID, "free tier only (D-001)"
em = importlib.import_module("23_error_modes")   # error-mode code of note 21
lr15 = importlib.import_module("15_single_condition_long")  # profile and S / M metrics of note 12
cd17 = importlib.import_module("17_adapter_conditioning")   # effective rank of note 15

OUT = Path("artifacts/mixed_k")
NAME = "mixk_s0_d24"
RUN = OUT / NAME
EPS, LR_EFF, STEPS = 1e4, 2.9e-4, 250
DATA_SEED = 24
EVALS = [0, 50, 100, 150, 200, 250]
EXPORTS = [150]  # plus the final export at 250
LONG_TTL = 30 * 86400
ERR_SEED, ERR_N, KS = 24024, 200, (1, 2, 3, 4, 5, 6)
assert ERR_SEED != tl.EVAL_SEED and not (DATA_SEED * 1_000_000 <= ERR_SEED < (DATA_SEED + 1) * 1_000_000)
MODEL = "mixk250"

# point the note-21 code at this probe's examples and files
em.N, em.SEED, em.OUT, em.RAW, em.KS = ERR_N, ERR_SEED, OUT / "error_modes", OUT / "error_modes" / "raw", KS


def cfg():
    return tl.Config(name=NAME, out_dir=RUN, optimizer="adamw", lr=LR_EFF * EPS, rank=8, lora_seed=0,
                     data_seed=DATA_SEED, train_conds=["k2", "k3", "k4"], batch=32, steps=STEPS,
                     eval_steps=EVALS, eval_conds=["k1", "k2", "k3", "k4", "k5", "k6", "reverse"],
                     early_stop_acc=2.0, adam_eps=EPS, adam_beta1=0.9, adam_beta2=0.95, weight_decay=0.0,
                     grad_clip_norm=1500.0, max_in_flight=16, diverge_loss=None, export_steps=EXPORTS,
                     export_step0=False, save_state=True, state_ttl_steps={150: LONG_TTL, 250: LONG_TTL})


def train_done():
    p = RUN / "adapter_stats.json"
    return p.exists() and json.loads(p.read_text()).get("step") == STEPS


def train():
    if train_done():
        print("[train] done, skipping", flush=True)
        return
    for attempt in range(2):
        log = RUN / "train_log.jsonl"
        resume = log.exists() and tl._last_state(log)[0] is not None
        print(f"[train] attempt {attempt} resume={resume} {time.strftime('%H:%M:%S')}", flush=True)
        try:
            s = tl.run(cfg(), resume=resume)
            print(f"[train] finished {json.dumps(s['timing'])}", flush=True)
            return
        except Exception:  # noqa: BLE001
            print(f"[train] failed:\n{traceback.format_exc()[-2000:]}", flush=True)
            time.sleep(60)
    sys.exit(1)


def states():
    out = {}
    for line in (RUN / "train_log.jsonl").read_text().splitlines():
        r = json.loads(line)
        if r.get("type") == "state":
            out[r["step"]] = r
    return out


# ---------------------------------------------------------------- error modes

def sample():
    assert train_done(), "train first"
    st250 = states()[STEPS]["path"]
    OUT.joinpath("error_modes").mkdir(parents=True, exist_ok=True)
    if not (em.OUT / "examples.json").exists():
        em.gen()
    if all(len(em.done(MODEL, k)) == ERR_N for k in KS):
        print("[sample] done", flush=True)
        return
    with em.Session() as S:
        pf = em.OUT / "sampler_path.json"
        if pf.exists():
            path = json.loads(pf.read_text())["path"]
        else:
            tc = tl.retry(S.log, lambda: S.sc.create_training_client_from_state(
                st250, base_model=MODEL_ID, user_metadata={"purpose": "mixed_k"}).result(), "create_from_state")
            path = tl.retry(S.log, lambda: tc.save_weights_for_sampler(
                "mixk_s0_d24_s250_sampler", ttl_seconds=LONG_TTL).result(), "save_for_sampler").path
            pf.write_text(json.dumps({"state": st250, "path": path, "saved": time.strftime("%Y-%m-%d %H:%M:%S")}))
        samp = tl.retry(S.log, lambda: S.sc.create_sampling_client(model_path=path).result(), "sampling_client")
        for k in KS:
            have = em.done(MODEL, k)
            exs = em.examples(k)
            todo = [i for i in range(ERR_N) if i not in have]
            if not todo:
                continue
            t0 = time.time()

            def one(i):
                e = exs[i]
                ids = tp.prompt_tokens(e, prefill=True) + [tp.LETTER_TOKENS[e.answer]]
                lp, top = em.request(S, samp, ids, f"{MODEL} k={k} {i}")
                return {"idx": i, "answer": e.answer, "path": "".join(e.path), "lp_answer": lp, "top": top}

            with open(em.RAW / f"{MODEL}_k{k}.jsonl", "a") as f, ThreadPoolExecutor(em.MAX_IN_FLIGHT) as pool:
                for row in pool.map(one, todo):
                    f.write(json.dumps(row) + "\n")
                    f.flush()
            print(f"[sample] k={k} {len(todo)} requests in {time.time()-t0:.0f}s", flush=True)


def error_tables():
    meta = {(r["k"], r["idx"]): r for r in json.loads((em.OUT / "examples.json").read_text())}
    T = {}
    for k in KS:
        rows = em.per_example(MODEL, k, meta)
        clean = [r for r in rows if not r["fk1_is_start"]]
        errs = [r for r in clean if not r["correct"]]
        nacc = sum(r["correct"] for r in rows)
        long_ = [r for r in rows if r["cycle_len"] >= em.JCOLS]
        tlj = Counter("off cycle" if r["top_letter_j"] is None else str(r["top_letter_j"]) for r in long_)
        allj = Counter("off cycle" if r["top_letter_j"] is None else str(r["top_letter_j"]) for r in rows)
        T[str(k)] = {
            "n": len(rows), "n_flagged_fk1_is_start": len(rows) - len(clean),
            "acc": nacc / len(rows), "acc_ci95": em.wilson(nacc, len(rows)), "n_correct": nacc,
            "n_greedy_not_letter": sum(not r["greedy_is_letter"] for r in rows),
            "errors_clean": em.shares(errs),
            "mean_mass_fj_clean": [sum(r["mass_j"][j] for r in clean) / len(clean) for j in range(k + 2)],
            "mean_mass_other_letters_clean": sum(r["mass_other_letters"] for r in clean) / len(clean),
            "mean_mass_outside_top20": sum(r["mass_outside_top20"] for r in rows) / len(rows),
            "max_mass_outside_top20": max(r["mass_outside_top20"] for r in rows),
            "n_cycle_ge_8": len(long_),
            "top_letter_j_cycle_ge_8": dict(sorted(tlj.items(), key=lambda kv: (len(kv[0]), kv[0]))),
            "top_letter_j_all": dict(sorted(allj.items(), key=lambda kv: (len(kv[0]), kv[0]))),
        }
        (em.OUT / f"per_example_{MODEL}_k{k}.json").write_text(json.dumps(rows))
    return T


# ---------------------------------------------------------------- adapter placement

def placement(stats_path):
    st = json.loads(Path(stats_path).read_text())
    m = lr15.metrics(lr15.profile(st))
    c = cd17.analyse(Path(stats_path))
    return {"file": str(stats_path), "norm": m["norm"], "S": m["S"], "M": m["10-13"], "loop_6_9": m["6-9"],
            "loop_14_17": m["14-17"], "profile": lr15.profile(st),
            "erank": {b: c["by_block"][b]["erank"]["mean"] for b in cd17.BLOCKS},
            "prelude_share": sum(x * x for x in lr15.profile(st)[:6]) / m["norm"] ** 2,
            "coda_share": sum(x * x for x in lr15.profile(st)[18:]) / m["norm"] ** 2,
            "looped_share_by_module": {g: v["looped_share"] for g, v in tl.summarize_stats(st)["B_fro"].items()
                                       if g.startswith(("attn", "mlp"))}}


E2 = Path("artifacts/e2_single")
REFS = {  # (label, stats file, step, trained on, LoRA seed, data seed, clip)
    "k2_s0_long@250": (E2 / "sgd_k2_s0_long/adapter_stats.json", 250, "k = 2", 0, 1, 0),
    "k4_s0_long@150": (E2 / "sgd_k4_s0_long/adapter_stats_step150.json", 150, "k = 4", 0, 1, 0),
    "k4_s1_long@150": (E2 / "sgd_k4_s1_long/adapter_stats_step150.json", 150, "k = 4", 1, 1, 0),
    "k4_s1_long@250": (E2 / "sgd_k4_s1_long/adapter_stats.json", 250, "k = 4", 1, 1, 0),
    "pilot_mix_s0@150": (Path("artifacts/e2_pilot/sgd_lreff2.9e-4/adapter_stats.json"), 150, "k = 2, 3, 4", 0, 1, 0),
    "mix_s1@100": (E2 / "sgd_mix_s1/adapter_stats.json", 100, "k = 2, 3, 4", 1, 1, 0),
}
TRAJ = {"k2_s0_long": [50, 100, 150, 200, 250], "k4_s0_long": [50, 100, 150], "k4_s1_long": [50, 100, 150, 200, 250]}


def traj_file(run, s):
    d = E2 / f"sgd_{run}"
    return d / ("adapter_stats.json" if s == 250 else f"adapter_stats_step{s}.json")


def analyze():
    recs = [json.loads(l) for l in (RUN / "train_log.jsonl").read_text().splitlines() if l.strip()]
    ev = {r["step"]: r["summary"] for r in recs if r["type"] == "eval"}
    train = {r["step"]: r for r in recs if r["type"] == "train"}
    loss = {s: r["loss_mean"] for s, r in train.items()}
    spikes = {f"{a}-{b}": sum(loss[s] > 0.1 for s in range(a, b + 1) if s in loss)
              for a, b in ((1, 50), (51, 100), (101, 150), (151, 200), (201, 250))}
    med = {}
    for a, b in ((101, 150), (151, 200), (201, 250)):
        v = sorted(loss[s] for s in range(a, b + 1) if s in loss)
        med[f"{a}-{b}"] = v[len(v) // 2] if v else None
    by_cond_late = {c: sorted(train[s]["loss_by_cond"][c] for s in range(201, 251) if s in train)
                    for c in ("k2", "k3", "k4")}
    T = {"run": NAME, "config": json.loads((RUN / "config.json").read_text()),
         "states": {str(s): {"path": r["path"], "ttl": r.get("ttl")} for s, r in states().items()},
         "eval": {str(s): {c: v["acc"] for c, v in summ.items()} for s, summ in sorted(ev.items())},
         "train_loss": {"max": max(loss.values()), "argmax": max(loss, key=loss.get),
                        "n_steps": len(loss), "steps_above_0.1": spikes, "median": med,
                        "steps_above_2": [s for s, v in loss.items() if v > 2],
                        "late_201_250_median_by_cond": {c: v[len(v) // 2] for c, v in by_cond_late.items() if v}},
         "errors": json.loads((RUN / "errors.json").read_text()) if (RUN / "errors.json").exists() else [],
         "sdk_warnings": [w for r in recs if r["type"] == "end" for w in r.get("sdk_warnings", [])]}
    # optimizer metrics, if the server reported a clipped norm
    T["optim_metric_keys"] = sorted({k for r in train.values() for k in (r.get("optim_metrics") or {})})
    T["unclipped_grad_l2"] = {"step1": (train[1].get("optim_metrics") or {}).get("unclipped_grad_l2:mean"),
                              "max_after_step1": max((r.get("optim_metrics") or {}).get("unclipped_grad_l2:mean", 0)
                                                     for s, r in train.items() if s > 1),
                              "clip": T["config"]["grad_clip_norm"]}
    T["placement"] = {"mix_d24@150": placement(RUN / "adapter_stats_step150.json"),
                      "mix_d24@250": placement(RUN / "adapter_stats.json")}
    for lab, (f, s, cond, ls, ds, clip) in REFS.items():
        T["placement"][lab] = {**placement(f), "trained_on": cond, "lora_seed": ls, "data_seed": ds, "step": s}
    T["trajectories"] = {run: {str(s): {q: placement(traj_file(run, s))[q] for q in ("norm", "S", "M")}
                               for s in ss} for run, ss in TRAJ.items()}
    P = T["placement"]
    T["differences"] = {f"mix_d24@{s} - {ref}": {q: P[f"mix_d24@{s}"][q] - P[ref][q] for q in ("norm", "S", "M")}
                        | {"erank_loop": P[f"mix_d24@{s}"]["erank"]["loop"] - P[ref]["erank"]["loop"]}
                        for s in (150, 250) for ref in REFS}
    if all(len(em.done(MODEL, k)) == ERR_N for k in KS):
        T["error_modes"] = {"state": states()[STEPS]["path"], "seed": ERR_SEED, "n_per_k": ERR_N,
                            "sampler": json.loads((em.OUT / "sampler_path.json").read_text()),
                            "by_k": error_tables()}
    (OUT / "tables.json").write_text(json.dumps(T, indent=1, default=str))
    report(T)
    plot_placement(T)
    if "error_modes" in T:
        plot_errors(T)


def report(T):
    print("eval acc:", flush=True)
    for s, a in T["eval"].items():
        print(f"  {s:>4} " + " ".join(f"{c}:{v:.2f}" for c, v in a.items()))
    print("train loss:", json.dumps(T["train_loss"]))
    for lab, p in T["placement"].items():
        print(f"  {lab:18s} norm {p['norm']:.3f} S {p['S']:.4f} M {p['M']:.3f} erank "
              + " ".join(f"{b}:{v:.2f}" for b, v in p["erank"].items()))
    for lab, d in T["differences"].items():
        print(f"  {lab:36s} " + " ".join(f"d{q} {v:+.4f}" for q, v in d.items()))
    for k, d in T.get("error_modes", {}).get("by_k", {}).items():
        e = d["errors_clean"]
        print(f"  k={k} acc {d['acc']:.3f} errs {e['n']} " + " ".join(f"{c}={e[c]['count']}" for c in em.CATS)
              + f" | top-letter j (cycle>=8) {d['top_letter_j_cycle_ge_8']}")


# ---------------------------------------------------------------- figures

def plot_placement(T):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mlstyle import figsize
    from mlstyle import mpl as ms
    ms.use("blog")
    col = ms.color_map(["Trained on k = 2", "Trained on k = 4", "Trained on reverse", "Trained on k = 2, 3, 4"])
    c2, c4, cm = col["Trained on k = 2"], col["Trained on k = 4"], col["Trained on k = 2, 3, 4"]
    fig, ax = plt.subplots(figsize=figsize("blog"))
    for run, c, ls in (("k2_s0_long", c2, "-"), ("k4_s0_long", c4, "-"), ("k4_s1_long", c4, "--")):
        t = T["trajectories"][run]
        xs, ys = [v["norm"] for v in t.values()], [v["M"] for v in t.values()]
        ax.plot(xs, ys, color=c, ls=ls)
        ms.dots(ax, xs, ys, c)
    P = T["placement"]
    xs = [P["mix_d24@150"]["norm"], P["mix_d24@250"]["norm"]]
    ys = [P["mix_d24@150"]["M"], P["mix_d24@250"]["M"]]
    ax.plot(xs, ys, color=cm)
    ms.dots(ax, xs, ys, cm)
    for key in ("pilot_mix_s0@150", "mix_s1@100"):
        ax.scatter([P[key]["norm"]], [P[key]["M"]], s=34, facecolors="white", edgecolors=cm, linewidths=1.5, zorder=5)
    ax.set_xlabel("Total ‖B‖ (Frobenius, all layers)")
    ms.titles(ax, "Middle third of the loop against adapter size",
              "Filled: exports of this run and the single-k runs. Open: earlier mixed runs",
              ylabel="Share of looped ‖B‖² in layers 10 to 13",
              key={"k = 2": c2, "k = 4, seeds 0 and 1": c4, "k = 2, 3, 4": cm})
    ms.save(fig, str(OUT / "middle_share_vs_norm"))


def plot_errors(T):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from mlstyle import figsize
    from mlstyle import mpl as ms
    ms.use("blog")
    k4 = json.loads(Path("artifacts/error_modes/tables.json").read_text())["models"]["regen"]
    mix = T["error_modes"]["by_k"]
    fig, axes = plt.subplots(1, 2, figsize=figsize("blog_wide"), sharey=True)
    cols = [str(j) for j in range(em.JCOLS)] + ["Other"]
    for ax, src, ttl, first in ((axes[0], k4, "Trained on k = 4 (note 21)", True),
                                (axes[1], mix, "Trained on k = 2, 3, 4", False)):
        v = np.array([em.hop_shares(src[str(k)]) for k in KS]).T * 100
        ms.heatmap(ax, v, cols, [str(k) for k in KS], highlight=None)
        for r, k in enumerate(KS):
            ax.add_patch(plt.Rectangle((k, r), 1, 1, fill=False, ec="#16181d", lw=1.6, zorder=6))
        ax.set_xlabel("Hop index j of the most likely letter")
        ms.titles(ax, ttl, ylabel="Hop count k asked for" if first else None)
    ms.fig_titles(fig, "Hop index of the most likely letter, as % of each row (correct cell outlined)")
    ms.save(fig, str(OUT / "error_modes"))


if __name__ == "__main__":
    what = sys.argv[1:] or ["train", "sample", "analyze"]
    OUT.mkdir(parents=True, exist_ok=True)
    if "train" in what:
        train()
    if "sample" in what:
        sample()
    if "analyze" in what:
        analyze()

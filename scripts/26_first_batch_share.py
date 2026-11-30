"""How does the looped share S of the first update vary across first batches? (note 24)

Note 23 found that one SGD-mode update on the first mixed-k batch of data seed 24 has S = 0.689,
with 0.307 of the squared B norm in layers 0 to 5, against S of 0.930 to 0.943 on data seed 1's
first batch. This script measures the first update on the first batch of further data seeds and
looks for what in a batch moves weight into layers 0 to 5.

  collect   For each item of PLAN (first batch of data seeds 2 to 11, mixed k = 2, 3, 4, then a
            repeat of data seed 24, then the same seeds with k = 4 only): a fresh ServiceClient and
            rank-8 LoRA client (LoRA seed 0), one forward_backward and one optim_step in SGD mode
            (AdamW, lr 2.9, eps 1e4, so effective rate 2.9e-4, no clipping), one adapter export,
            per-(layer, module) norms, then the 371 MB file is deleted and the client closed.
            Resumable: finished items are skipped.
  topk      Top-20 log-probabilities of the untuned model at the answer position for every example
            of every first batch (sampler, deterministic per note 16).
  subset    The items of SUBSETS (the same procedure on part of one batch). Defined after a first look.
  analyze   tables.json and the figures.

Usage:
  .venv/bin/python scripts/26_first_batch_share.py collect
  .venv/bin/python scripts/26_first_batch_share.py topk
  .venv/bin/python scripts/26_first_batch_share.py subset
  .venv/bin/python scripts/26_first_batch_share.py analyze
Every Tinker call uses the free-tier model ID. One ServiceClient at a time, always closed.
"""
import importlib, json, math, os, shutil, sys, time, traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import train_lib as tl  # noqa: E402
import task_pointer as tp  # noqa: E402

MODEL_ID = "thinkingmachines/Inkling-2-Mini:peft:65536:free"
assert tl.MODEL_ID == MODEL_ID, "free tier only (D-001)"

OUT = Path("artifacts/first_batch_share")
S1 = OUT / "step1"
EPS, LR_EFF = 1e4, 2.9e-4
MIX = ["k2", "k3", "k4"]
LOOP, PRE = range(6, 18), range(0, 6)
MIN_FREE_GB = 3.0

# tag: (train conditions, data seed, kept example indices or None for all)
PLAN = {f"mix_d{s}": (MIX, s, None) for s in range(2, 12)}
PLAN["mix_d24_rep"] = (MIX, 24, None)
PLAN.update({f"k4_d{s}": (["k4"], s, None) for s in range(2, 12)})
# Parts of data seed 24's first mixed batch, chosen one after another by bisection (note 24): each
# next part halves the part whose prelude gradient was large. Indices are positions in the batch
# (0-10 are k = 2, 11-21 k = 3, 22-31 k = 4).
SUBSETS = {"d24_part_0_15": (MIX, 24, list(range(0, 16))),
           "d24_part_0_7": (MIX, 24, list(range(0, 8))),      # normal, so the cause is in 8 to 15
           "d24_part_8_11": (MIX, 24, list(range(8, 12)))}

# earlier step-1 exports with the same settings (LoRA seed 0, SGD mode, no clipping)
OLD = {"mix_d1": (Path("artifacts/e2_pilot/sgd_lreff2.9e-4"), MIX, 1),
       "mix_d24": (Path("artifacts/mixed_k_share/mixk_s0_d24_noclip"), MIX, 24),
       "k4_d1": (Path("artifacts/e2_single/sgd_k4_s0"), ["k4"], 1)}


def cfg_for(conds, ds):
    return tl.Config(name="first_batch", out_dir=OUT / "unused", optimizer="adamw", lr=LR_EFF * EPS, rank=8,
                     lora_seed=0, data_seed=ds, train_conds=conds, batch=32, steps=1, adam_eps=EPS,
                     adam_beta1=0.9, adam_beta2=0.95, weight_decay=0.0, grad_clip_norm=0.0)


def first_batch(conds, ds):
    return tl.train_batch(cfg_for(conds, ds), 0)


def free_gb():
    return shutil.disk_usage(str(OUT)).free / 1e9


# ---------------------------------------------------------------- one step-1 export

def step1(tag, conds, ds, keep, log):
    out = S1 / f"{tag}.json"
    if out.exists():
        print(f"[{tag}] done, skipping", flush=True)
        return
    fg = free_gb()
    assert fg > MIN_FREE_GB, f"only {fg:.1f} GB free"
    cfg = cfg_for(conds, ds)
    exs = first_batch(conds, ds)
    idx = list(range(len(exs))) if keep is None else list(keep)
    exs = [exs[i] for i in idx]
    datums = [tp.to_datum(e) for e in exs]
    params = tl._optim_params(cfg)
    import tinker
    t0 = time.time()
    sc, rest = tinker.ServiceClient(), tinker.RestClient()
    status, detail = "errored", ""
    try:
        tc = tl.retry(log, lambda: sc.create_lora_training_client(
            base_model=MODEL_ID, rank=8, seed=0, train_mlp=True, train_attn=True, train_unembed=True,
            optimizer=types_adam(),
            user_metadata={"purpose": "first_batch_share", "run": tag}).result(), f"{tag}:create")
        t1 = time.time()

        def _step():
            fbf = tc.forward_backward(datums, "cross_entropy")
            opf = tc.optim_step(params)
            return fbf.result(timeout=tl.STEP_TIMEOUT), opf.result(timeout=tl.STEP_TIMEOUT)
        fb, op = tl.retry(log, _step, f"{tag}:step")
        t2 = time.time()
        lps = tl._answer_logps(fb, datums)
        stats, _ = tl.export_and_stats(log, tc, rest, f"fbs-{tag}", 3600)
        t3 = time.time()
        for r in stats["rows"]:
            r.pop("B_sv", None)
        rec = {"tag": tag, "conds": conds, "data_seed": ds, "kept_idx": idx, "lora_seed": 0, "lr": cfg.lr,
               "adam_eps": EPS, "grad_clip_norm": 0.0, "model": MODEL_ID,
               "example_loss": [-x for x in lps], "conds_of_examples": [f"k{e.k}" for e in exs],
               "fb_metrics": fb.metrics, "optim_metrics": getattr(op, "metrics", None),
               "seconds": {"create": round(t1 - t0, 1), "step": round(t2 - t1, 1), "export": round(t3 - t2, 1)},
               "stats": stats, "free_gb_before": round(fg, 1)}
        out.write_text(json.dumps(rec))
        status, detail = "success", f"first_batch_share {tag}"
        print(f"[{tag}] loss {sum(rec['example_loss'])/len(lps):.3f} create {t1-t0:.0f}s step {t2-t1:.0f}s "
              f"export {t3-t2:.0f}s S {share(profile(stats))[0]:.3f}", flush=True)
    except Exception as e:  # noqa: BLE001
        detail = f"{type(e).__name__}: {e}"[:500]
        raise
    finally:
        try:
            sc.close(status, detail=detail).result()
        except Exception as e:  # noqa: BLE001
            log.error("close", e, 0, False)


def types_adam():
    from tinker import types
    return types.AdamOptimizerConfig()


def run_items(items):
    S1.mkdir(parents=True, exist_ok=True)
    log = tl.RunLog(OUT, append=True)
    t_start = time.time()
    try:
        for tag, (conds, ds, keep) in items.items():
            for attempt in range(2):
                try:
                    step1(tag, conds, ds, keep, log)
                    break
                except Exception:  # noqa: BLE001
                    print(f"[{tag}] failed attempt {attempt}:\n{traceback.format_exc()[-1500:]}", flush=True)
                    time.sleep(60)
            print(f"  elapsed {(time.time()-t_start)/60:.1f} min", flush=True)
    finally:
        log.close()


# ---------------------------------------------------------------- untuned top-20 at the answer position

def all_batches():
    B = {}
    for tag, (conds, ds, keep) in {**PLAN, **{k: (c, d, None) for k, (_, c, d) in OLD.items()}}.items():
        key = f"{'mix' if conds == MIX else 'k4'}_d{ds}"
        B[key] = (conds, ds)
    return B


def topk():
    f = OUT / "topk.json"
    T = json.loads(f.read_text()) if f.exists() else {}
    import tinker
    log = tl.RunLog(OUT, append=True)
    sc = tinker.ServiceClient()
    status, detail = "errored", ""
    try:
        samp = tl.retry(log, lambda: sc.create_sampling_client(base_model=MODEL_ID).result(), "sampling_client")
        for key, (conds, ds) in sorted(all_batches().items()):
            if key in T:
                continue
            exs = first_batch(conds, ds)
            with ThreadPoolExecutor(8) as pool:
                rows = list(pool.map(lambda e: tl.score(log, samp, e), exs))
            T[key] = rows
            f.write_text(json.dumps(T))
            print(f"[topk] {key} acc {sum(r['greedy_correct'] for r in rows)/len(rows):.2f}", flush=True)
        status, detail = "success", "first_batch_share topk"
    finally:
        try:
            sc.close(status, detail=detail).result()
        except Exception as e:  # noqa: BLE001
            log.error("close", e, 0, False)
        log.close()


# ---------------------------------------------------------------- analysis helpers

def profile(stats, group=None):
    p = [0.0] * 24
    for r in stats["rows"]:
        if r["layer"] is None:
            continue
        if group == "attn" and not r["module"].startswith("attn"):
            continue
        if group == "mlp" and not r["module"].startswith("mlp"):
            continue
        p[r["layer"]] += r["B_fro"] ** 2
    return p  # squared norms


def share(p):
    tot = sum(p)
    return sum(p[i] for i in LOOP) / tot, sum(p[i] for i in PRE) / tot


def load_items():
    """tag -> record with stats, for new step-1 exports and the earlier ones in OLD."""
    R = {}
    for f in sorted(S1.glob("*.json")):
        r = json.loads(f.read_text())
        R[r["tag"]] = r
    for tag, (d, conds, ds) in OLD.items():
        cf = json.loads((d / "config.json").read_text())
        assert (cf["lora_seed"], cf["lr"], cf["adam_eps"], cf["grad_clip_norm"], cf["rank"], cf["batch"],
                cf["train_conds"], cf["data_seed"]) == (0, 2.9, EPS, 0.0, 8, 32, conds, ds), (tag, cf)
        step1_loss = None
        for line in (d / "train_log.jsonl").read_text().splitlines():
            x = json.loads(line)
            if x.get("type") == "train" and x["step"] == 1:
                step1_loss = x["loss_mean"]
        R[tag] = {"tag": tag, "conds": conds, "data_seed": ds, "kept_idx": list(range(32)), "old_dir": str(d),
                  "stats": json.loads((d / "adapter_stats_step1.json").read_text()), "loss_mean_log": step1_loss}
    return R


def spearman(x, y):
    def rank(v):
        o = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        i = 0
        while i < len(o):
            j = i
            while j + 1 < len(o) and v[o[j + 1]] == v[o[i]]:
                j += 1
            for q in range(i, j + 1):
                r[o[q]] = (i + j) / 2
            i = j + 1
        return r
    a, b = rank(x), rank(y)
    ma, mb = sum(a) / len(a), sum(b) / len(b)
    num = sum((p - ma) * (q - mb) for p, q in zip(a, b))
    den = math.sqrt(sum((p - ma) ** 2 for p in a) * sum((q - mb) ** 2 for q in b))
    return num / den if den else None


def batch_descriptors(key, conds, ds, keep, topk_rows):
    exs = first_batch(conds, ds)
    idx = list(range(len(exs))) if keep is None else keep
    rows = [topk_rows[i] for i in idx]
    exs = [exs[i] for i in idx]
    loss = [-r["logprob_correct"] for r in rows]
    tot = sum(loss)
    n_tok = [len(tp.sft_tokens(e)[0]) for e in exs]
    gpi = [r["greedy_path_index"] for r in rows]
    D = {"n": len(rows), "loss_mean": tot / len(rows), "loss_max": max(loss),
         "top1_loss_share": max(loss) / tot, "top3_loss_share": sum(sorted(loss)[-3:]) / tot,
         "acc_untuned": sum(r["greedy_correct"] for r in rows) / len(rows),
         "share_greedy_one_hop": sum(g == 1 for g in gpi) / len(rows),
         "share_greedy_start": sum(g == 0 for g in gpi) / len(rows),
         "share_greedy_off_path": sum(g is None for g in gpi) / len(rows),
         "mean_tokens": sum(n_tok) / len(n_tok), "n_distinct_answers": len({e.answer for e in exs})}
    for c in sorted({f"k{e.k}" for e in exs}):
        ls = [l for l, e in zip(loss, exs) if f"k{e.k}" == c]
        D[f"loss_{c}"] = sum(ls) / len(ls)
        D[f"n_{c}"] = len(ls)
    return D, loss


def analyze():
    R = load_items()
    TK = json.loads((OUT / "topk.json").read_text()) if (OUT / "topk.json").exists() else {}
    T = {"items": {}, "notes": "S and prelude share are shares of the squared B norm over layers 0-23 (lm_head "
                               "excluded). grad_norm = ||Delta B||_F / lr_eff (SGD mode, first step)."}
    for tag, r in sorted(R.items()):
        st = r["stats"]
        p = profile(st)
        pa, pm = profile(st, "attn"), profile(st, "mlp")
        tot = sum(p)
        S, pre = share(p)
        by_mod = {}
        for x in st["rows"]:
            if x["layer"] is not None and x["layer"] in PRE:
                by_mod[x["module"]] = by_mod.get(x["module"], 0.0) + x["B_fro"] ** 2
        lm = [x["B_fro"] for x in st["rows"] if x["layer"] is None]
        it = {"conds": "mix" if r["conds"] == MIX else "+".join(r["conds"]), "data_seed": r["data_seed"],
              "n_examples": len(r["kept_idx"]), "kept_idx": r["kept_idx"], "source": r.get("old_dir", "new"),
              "S": S, "prelude_share": pre, "coda_share": 1 - S - pre,
              "norm": math.sqrt(tot), "grad_norm": math.sqrt(tot) / LR_EFF, "lm_head_B_fro": lm,
              "layer_share": [x / tot for x in p],
              "attn_frac_of_total": sum(pa) / tot, "attn_frac_of_prelude": sum(pa[i] for i in PRE) / sum(p[i] for i in PRE),
              "M": sum(p[i] for i in range(10, 14)) / sum(p[i] for i in LOOP),
              "prelude_grad_norm": math.sqrt(sum(p[i] for i in PRE)) / LR_EFF,
              "loop_grad_norm": math.sqrt(sum(p[i] for i in LOOP)) / LR_EFF,
              "S_attn": share(pa)[0], "prelude_share_attn": share(pa)[1],
              "S_mlp": share(pm)[0], "prelude_share_mlp": share(pm)[1],
              "prelude_by_module_frac": {m: v / sum(by_mod.values()) for m, v in sorted(by_mod.items())},
              "optim_metrics": r.get("optim_metrics"), "seconds": r.get("seconds")}
        if "example_loss" in r:
            it["loss_mean_train"] = sum(r["example_loss"]) / len(r["example_loss"])
        if r.get("loss_mean_log") is not None:
            it["loss_mean_train"] = r["loss_mean_log"]
        key = f"{'mix' if r['conds'] == MIX else 'k4'}_d{r['data_seed']}"
        if key in TK:
            keep = None if len(r["kept_idx"]) == 32 else r["kept_idx"]
            it["descriptors"], it["example_loss_untuned"] = batch_descriptors(key, r["conds"], r["data_seed"], keep, TK[key])
        T["items"][tag] = it
    full = {t: v for t, v in T["items"].items() if v["n_examples"] == 32}
    for grp in ("mix", "k4"):
        g = {t: v for t, v in full.items() if v["conds"] == grp and not t.endswith("_rep")}
        if not g:
            continue
        Ss = sorted(v["S"] for v in g.values())
        T[f"summary_{grp}"] = {"n_batches": len(g), "S_sorted": Ss, "S_median": Ss[len(Ss) // 2] if len(Ss) % 2 else
                               (Ss[len(Ss) // 2 - 1] + Ss[len(Ss) // 2]) / 2,
                               "prelude_sorted": sorted(v["prelude_share"] for v in g.values()),
                               "tags_by_S": sorted(g, key=lambda t: g[t]["S"])}
        with_d = {t: v for t, v in g.items() if "descriptors" in v}
        if len(with_d) >= 5:
            names = list(next(iter(with_d.values()))["descriptors"])
            T[f"spearman_prelude_{grp}"] = {
                d: spearman([v["descriptors"][d] for v in with_d.values()], [v["prelude_share"] for v in with_d.values()])
                for d in names if len({v["descriptors"][d] for v in with_d.values()}) > 1}
            T[f"spearman_prelude_{grp}_n"] = len(with_d)
    normal = {t: v for t, v in full.items() if not t.startswith("mix_d24")}
    T["normal_batches"] = {
        "n": len(normal), "tags": sorted(normal),
        **{f"{q}_{f}": fn(v[q] for v in normal.values()) for q in ("S", "prelude_share", "M", "prelude_grad_norm",
                                                                       "loop_grad_norm", "grad_norm",
                                                                       "attn_frac_of_prelude")
           for f, fn in (("min", min), ("max", max))},
        "layer_share_mean": [sum(v["layer_share"][i] for v in normal.values()) / len(normal) for i in range(24)],
        "prelude_by_module_frac_mean": {m: sum(v["prelude_by_module_frac"][m] for v in normal.values()) / len(normal)
                                        for m in next(iter(normal.values()))["prelude_by_module_frac"]}}
    # exact (Clopper-Pearson) 95% interval for the rate of low-S first batches: 1 of the 23 distinct batches
    n_b, x_b = len(normal) + 1, 1
    def cdf(p):
        return sum(math.comb(n_b, j) * p ** j * (1 - p) ** (n_b - j) for j in range(x_b + 1))
    lo_, hi_ = 0.0, 1.0
    for _ in range(100):
        mid = (lo_ + hi_) / 2
        lo_, hi_ = (mid, hi_) if cdf(mid) > 0.025 else (lo_, mid)
    T["low_S_rate"] = {"low": x_b, "batches": n_b, "ci95": [1 - 0.975 ** (1 / n_b), lo_]}
    for grp in ("mix", "k4"):
        Ms = [v["M"] for t, v in normal.items() if v["conds"] == grp]
        T["normal_batches"][f"M_{grp}_range"] = [min(Ms), max(Ms)]
    for t in ("mix_d24", "mix_d24_rep"):
        if t in T["items"]:
            T["items"][t]["layer_share_ratio_to_normal_mean"] = [
                a / b for a, b in zip(T["items"][t]["layer_share"], T["normal_batches"]["layer_share_mean"])]
    # bisection of data seed 24's batch. The step-1 gradient is a sum over examples, so for the prelude
    # part of the gradient |g(12..15)| >= |g(0..15)| - |g(0..7)| - |g(8..11)| (triangle inequality)
    I = T["items"]
    if all(t in I for t in ("d24_part_0_15", "d24_part_0_7", "d24_part_8_11")):
        T["bisection"] = {q: {"part_0_15": I["d24_part_0_15"][q], "part_0_7": I["d24_part_0_7"][q],
                              "part_8_11": I["d24_part_8_11"][q],
                              "lower_bound_part_12_15": I["d24_part_0_15"][q] - I["d24_part_0_7"][q] - I["d24_part_8_11"][q]}
                          for q in ("prelude_grad_norm", "loop_grad_norm", "grad_norm")}
        # per-example descriptors of the four remaining candidates against all 736 first-batch examples
        exs_all, rows_all = [], []
        for key, (conds, ds) in sorted(all_batches().items()):
            for i, (e, r) in enumerate(zip(first_batch(conds, ds), TK[key])):
                exs_all.append((key, i, e))
                rows_all.append(r)
        def desc(e, r):
            f = e.tables["A"]
            return {"k": e.k, "path": "".join(e.path), "loss_untuned": -r["logprob_correct"], "greedy": r["greedy"],
                    "greedy_path_index": r["greedy_path_index"], "n_fixed_points": sum(f[y] == y for y in tp.LETTERS)}
        D = [desc(e, r) for (_, _, e), r in zip(exs_all, rows_all)]
        cand = [D[j] | {"idx": i} for j, (key, i, e) in enumerate(exs_all) if key == "mix_d24" and 12 <= i <= 15]
        for c in cand:
            c["loss_percentile"] = sum(d["loss_untuned"] < c["loss_untuned"] for d in D) / len(D)
            c["fixed_points_percentile"] = sum(d["n_fixed_points"] < c["n_fixed_points"] for d in D) / len(D)
        T["bisection"]["candidates_12_15"] = cand
        T["bisection"]["n_population"] = len(D)
    # the k = 4 part of a mixed batch can share examples with the k = 4 batch of the same data seed
    T["shared_examples_mix_k4_same_seed"] = {
        s: len({e.prompt for e in first_batch(MIX, s)} & {e.prompt for e in first_batch(["k4"], s)}) for s in range(1, 12)}
    T["mix_vs_k4_same_seed"] = {s: [full[f"mix_d{s}"]["S"], full[f"k4_d{s}"]["S"]] for s in range(1, 12)
                                if f"mix_d{s}" in full and f"k4_d{s}" in full}
    if "mix_d24" in full and "mix_d24_rep" in full:
        a, b = T["items"]["mix_d24"], T["items"]["mix_d24_rep"]
        T["d24_repeat"] = {"S": [a["S"], b["S"]], "prelude": [a["prelude_share"], b["prelude_share"]],
                           "profile_cos": cos_sim(a["layer_share"], b["layer_share"])}
    (OUT / "tables.json").write_text(json.dumps(T, indent=1))
    for t, v in sorted(T["items"].items(), key=lambda kv: (kv[1]["conds"], kv[1]["S"])):
        d = v.get("descriptors", {})
        print(f"{t:14s} n={v['n_examples']:2d} S {v['S']:.3f} pre {v['prelude_share']:.3f} coda {v['coda_share']:.3f} "
              f"g {v['grad_norm']:.0f} attn/pre {v['attn_frac_of_prelude']:.2f} preA {v['prelude_share_attn']:.3f} "
              f"preM {v['prelude_share_mlp']:.3f} loss {v.get('loss_mean_train', float('nan')):.3f} "
              f"acc0 {d.get('acc_untuned', float('nan')):.2f} top1 {d.get('top1_loss_share', float('nan')):.2f}")
    plot(T)
    for k in [k for k in T if k.startswith("spearman") or k.startswith("summary") or k in ("mix_vs_k4_same_seed", "d24_repeat")]:
        print(k, json.dumps(T[k]))
    return T


def plot(T):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mlstyle import figsize
    from mlstyle import mpl as ms
    ms.use("blog")
    I = T["items"]
    col = ms.color_map(["Mixed k = 2, 3, 4", "k = 4 only", "Seed 24 first half (16 examples)"])

    # figure 1: S of the first update for every first batch
    fig, ax = plt.subplots(figsize=figsize("blog"))
    seeds = list(range(1, 12)) + [24]
    pos = {s: i for i, s in enumerate(seeds)}
    for grp, name, dx in (("mix", "Mixed k = 2, 3, 4", -0.12), ("k4", "k = 4 only", 0.12)):
        xs, ys = [], []
        for t, v in I.items():
            if v["conds"] == grp and v["n_examples"] == 32:
                xs.append(pos[v["data_seed"]] + dx)
                ys.append(v["S"])
        ms.dots(ax, xs, ys, col[name])
    ax.set_xticks(range(len(seeds)), [str(s) for s in seeds])
    ax.set_xlabel("Data seed of the first batch")
    ms.titles(ax, "One of 23 first batches gives a low looped share",
              ylabel="Looped share S of the first update", key={k: col[k] for k in ("Mixed k = 2, 3, 4", "k = 4 only")})
    ms.save(fig, str(OUT / "share_by_batch"))
    plt.close(fig)

    # figure 2: per-layer share of squared B norm
    fig, ax = plt.subplots(figsize=(7.2, 3.9))
    ax.axvspan(5.5, 17.5, color="#16181d", alpha=0.06, lw=0)
    first = True
    for t, v in I.items():
        if v["n_examples"] == 32 and not t.startswith("mix_d24"):
            ax.plot(range(24), v["layer_share"], color="#b8bcc4", lw=1.0, alpha=0.8,
                    label="Other 22 batches" if first else None)
            first = False
    for t in ("mix_d24", "mix_d24_rep"):
        ax.plot(range(24), I[t]["layer_share"], color=col["Mixed k = 2, 3, 4"], lw=1.8,
                label="Seed 24, two runs" if t == "mix_d24" else None)
    if "d24_part_0_15" in I:
        ax.plot(range(24), I["d24_part_0_15"]["layer_share"], color=col["Seed 24 first half (16 examples)"], lw=1.8,
                ls="--", label="Seed 24, examples 0 to 15")
    ax.set_yscale("log")
    ax.set_xlabel("Layer (shaded: looped layers 6 to 17)")
    ms.titles(ax, "Data seed 24's first update puts more weight in layers 0 to 5",
              ylabel="Share of squared ‖B‖", key={"Other 22 batches": "#b8bcc4",
                                                  "Seed 24, two runs": col["Mixed k = 2, 3, 4"],
                                                  "Seed 24, examples 0 to 15": col["Seed 24 first half (16 examples)"]})
    ms.save(fig, str(OUT / "layer_share"))
    plt.close(fig)


def cos_sim(a, b):
    return sum(x * y for x, y in zip(a, b)) / math.sqrt(sum(x * x for x in a) * sum(y * y for y in b))


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    what = sys.argv[1:2]
    if what == ["collect"]:
        run_items(PLAN)
    elif what == ["topk"]:
        topk()
    elif what == ["subset"]:
        tags = sys.argv[2:] or list(SUBSETS)
        run_items({t: SUBSETS[t] for t in tags})
    elif what == ["analyze"]:
        analyze()
    else:
        sys.exit(__doc__)

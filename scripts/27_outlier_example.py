"""Which example of data seed 24's first batch loads layers 0 to 5, and why? (note 25)

Note 24 bisected data seed 24's first mixed batch and found that examples 12 to 15 (four k = 3
examples) carry a prelude (layers 0 to 5) gradient norm of at least 953. This script reads the
first-update gradient of single examples with the settings of note 24.

  topk      Untuned top-20 log-probabilities at the answer position for every example of the 23 first
            batches of note 24 (736 examples) and for the edited examples of EDITS. Sampler only.
  readout   For each item of ITEMS (or the tags given): a fresh ServiceClient and rank-8 LoRA client
            (LoRA seed 0), one forward_backward and one optim_step in SGD mode (AdamW, lr 2.9, eps 1e4,
            effective rate 2.9e-4, no clipping), one adapter export, per-(layer, module) norms, then the
            371 MB file is deleted and the client closed. The attention B matrices are kept in the
            scratchpad (never in artifacts) for cosines between examples. Resumable.
  analyze   tables.json and the figure.

The training loss is a sum over examples (Tinker reports loss:sum, note 24), so a one-example readout
is that example's term of the batch gradient and its norm compares directly with batch norms.

Usage:
  .venv/bin/python scripts/27_outlier_example.py topk
  .venv/bin/python scripts/27_outlier_example.py readout [tag ...]
  .venv/bin/python scripts/27_outlier_example.py analyze
Every Tinker call uses the free-tier model ID. One ServiceClient at a time, always closed.
"""
import copy, importlib, json, math, os, random, shutil, sys, tempfile, time, traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import train_lib as tl  # noqa: E402
import task_pointer as tp  # noqa: E402
fbs = importlib.import_module("26_first_batch_share")

MODEL_ID = "thinkingmachines/Inkling-2-Mini:peft:65536:free"
assert tl.MODEL_ID == MODEL_ID == fbs.MODEL_ID, "free tier only (D-001)"

OUT = Path("artifacts/outlier_example")
RO = OUT / "readout"
SCRATCH = Path(os.environ.get("OUTLIER_SCRATCH", "/private/tmp/claude-501/-Users-fanpu-ml-inkling-2-mini-free-research/27140600-7d1d-5428-8463-08c95fe3b37a/scratchpad/outlier_example"))
EPS, LR_EFF = 1e4, 2.9e-4
MIX = fbs.MIX
LOOP, PRE = range(6, 18), range(0, 6)
MIN_FREE_GB = 3.0


def batch24():
    return fbs.first_batch(MIX, 24)


def with_table(e, f, start=None, k=None, order=None, rng_seed=0):
    """A copy of example e with table f (and optionally start letter, k and table line order)."""
    k = e.k if k is None else k
    start = e.path[0] if start is None else start
    path = tp._path(f, start, k)
    assert len(set(path)) == k + 1
    keys = order if order is not None else _line_order(e)
    body = "\n".join(f"{x} -> {f[x]}" for x in keys)
    head, rest = e.prompt.split("\n\n", 1)
    _, q = rest.rsplit("\n\n", 1)
    q = q.replace(f"Start letter: {e.path[0]}", f"Start letter: {start}").replace(
        f"Number of steps: {e.k}", f"Number of steps: {k}")
    prompt = "\n\n".join([head, body, q])
    return tp.Example(prompt, path[-1], k, path, e.variant, e.table, {"A": dict(f)})


def _line_order(e):
    return [l.split(" -> ")[0] for l in e.prompt.split("\n") if " -> " in l]


def edit_fixed_points(e):
    """Remove the fixed points of e's table that are off the path by swapping their images in pairs
    (x -> x, y -> y becomes x -> y, y -> x). The path and the line order stay the same."""
    f = dict(e.tables["A"])
    fp = [x for x in tp.LETTERS if f[x] == x and x not in e.path]
    assert len(fp) % 2 == 0, fp
    for a, b in zip(fp[::2], fp[1::2]):
        f[a], f[b] = b, a
    return with_table(e, f)


def edit_shuffle_lines(e, seed="note25-shuffle"):
    """The same function, start and k with the 26 table lines in a new random order."""
    order = _line_order(e)
    random.Random(seed).shuffle(order)
    return with_table(e, dict(e.tables["A"]), order=order)


# edited examples, defined after the first four readouts showed that example 15 alone carries the
# prelude gradient (see note 25)
EDITS = {"ex15_no_fixed_points": lambda: edit_fixed_points(batch24()[15]),
         "ex15_shuffled_lines": lambda: edit_shuffle_lines(batch24()[15])}


def example_for(spec):
    """spec: ("batch", conds_key, data_seed, index) or ("edit", name)."""
    if spec[0] == "batch":
        conds = MIX if spec[1] == "mix" else ["k4"]
        return fbs.first_batch(conds, spec[2])[spec[3]]
    return EDITS[spec[1]]()


ITEMS = {f"d24_ex{i}": ("batch", "mix", 24, i) for i in (12, 13, 14, 15)}
# second round: two edits of example 15 and the two highest-loss examples of the other 22 first batches
ITEMS.update({"ex15_no_fixed_points": ("edit", "ex15_no_fixed_points"),
              "ex15_shuffled_lines": ("edit", "ex15_shuffled_lines"),
              "mix_d2_ex19": ("batch", "mix", 2, 19),
              "k4_d8_ex0": ("batch", "k4", 8, 0)})


def free_gb():
    return shutil.disk_usage(str(OUT)).free / 1e9


# ---------------------------------------------------------------- one readout

def readout(tag, spec, log):
    out = RO / f"{tag}.json"
    if out.exists():
        print(f"[{tag}] done, skipping", flush=True)
        return
    fg = free_gb()
    assert fg > MIN_FREE_GB, f"only {fg:.1f} GB free"
    assert len(list(SCRATCH.glob("**/*.safetensors"))) == 0
    e = example_for(spec)
    datums = [tp.to_datum(e)]
    cfg = fbs.cfg_for(MIX, 24)
    params = tl._optim_params(cfg)
    import tinker
    from tinker import types
    t0 = time.time()
    sc, rest = tinker.ServiceClient(), tinker.RestClient()
    status, detail = "errored", ""
    try:
        tc = tl.retry(log, lambda: sc.create_lora_training_client(
            base_model=MODEL_ID, rank=8, seed=0, train_mlp=True, train_attn=True, train_unembed=True,
            optimizer=types.AdamOptimizerConfig(),
            user_metadata={"purpose": "outlier_example", "run": tag}).result(), f"{tag}:create")
        t1 = time.time()

        def _step():
            fbf = tc.forward_backward(datums, "cross_entropy")
            opf = tc.optim_step(params)
            return fbf.result(timeout=tl.STEP_TIMEOUT), opf.result(timeout=tl.STEP_TIMEOUT)
        fb, op = tl.retry(log, _step, f"{tag}:step")
        t2 = time.time()
        lps = tl._answer_logps(fb, datums)
        exp = tl.retry(log, lambda: tc.save_weights_external(f"oe-{tag}", ttl_seconds=3600).result(), f"{tag}:export")
        tmp = Path(tempfile.mkdtemp(prefix="oe_", dir=str(SCRATCH)))
        try:
            st, conf = tl.download_adapter(log, rest, exp.path, tmp)
            size = st.stat().st_size
            stats, _ = tl.adapter_stats(st, conf)
            keep_attn_B(st, SCRATCH / "attnB" / f"{tag}.npz")
            st.unlink()
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
        t3 = time.time()
        for r in stats["rows"]:
            r.pop("B_sv", None)
        stats["export_path"], stats["file_bytes"] = exp.path, size
        rec = {"tag": tag, "spec": list(spec), "example": e.to_json(), "lora_seed": 0, "lr": cfg.lr,
               "adam_eps": EPS, "grad_clip_norm": 0.0, "model": MODEL_ID, "example_loss": -lps[0],
               "fb_metrics": fb.metrics, "optim_metrics": getattr(op, "metrics", None),
               "seconds": {"create": round(t1 - t0, 1), "step": round(t2 - t1, 1), "export": round(t3 - t2, 1)},
               "stats": stats, "free_gb_before": round(fg, 1)}
        out.write_text(json.dumps(rec))
        status, detail = "success", f"outlier_example {tag}"
        p = fbs.profile(stats)
        print(f"[{tag}] loss {-lps[0]:.3f} create {t1-t0:.0f}s step {t2-t1:.0f}s export {t3-t2:.0f}s "
              f"S {fbs.share(p)[0]:.3f} pre {fbs.share(p)[1]:.3f} "
              f"g {math.sqrt(sum(p))/LR_EFF:.0f} gpre {math.sqrt(sum(p[i] for i in PRE))/LR_EFF:.0f}", flush=True)
    except Exception as ex:  # noqa: BLE001
        detail = f"{type(ex).__name__}: {ex}"[:500]
        raise
    finally:
        try:
            sc.close(status, detail=detail).result()
        except Exception as ex:  # noqa: BLE001
            log.error("close", ex, 0, False)


def keep_attn_B(st_path, dest):
    """Attention lora_B of every layer as float32, for cosines between examples (scratchpad only)."""
    import numpy as np
    from safetensors import safe_open
    dest.parent.mkdir(parents=True, exist_ok=True)
    D = {}
    with safe_open(str(st_path), "pt") as f:
        for k in f.keys():
            m = tl.KEY_RE.match(k)
            if m and m[1] is not None and m[2].startswith("attn") and m[3] == "B":
                D[f"{int(m[1])}|{m[2]}"] = f.get_tensor(k).float().numpy()
    np.savez(dest, **D)


def run_items(items):
    RO.mkdir(parents=True, exist_ok=True)
    SCRATCH.mkdir(parents=True, exist_ok=True)
    log = tl.RunLog(OUT, append=True)
    t_start = time.time()
    try:
        for tag, spec in items.items():
            for attempt in range(2):
                try:
                    readout(tag, spec, log)
                    break
                except Exception:  # noqa: BLE001
                    print(f"[{tag}] failed attempt {attempt}:\n{traceback.format_exc()[-1500:]}", flush=True)
                    time.sleep(60)
            print(f"  elapsed {(time.time()-t_start)/60:.1f} min", flush=True)
    finally:
        log.close()


# ---------------------------------------------------------------- untuned top-20

def score20(log, samp, e):
    from tinker import types
    ids = tp.prompt_tokens(e, prefill=True) + [tp.LETTER_TOKENS[e.answer]]
    r = tl.retry(log, lambda: samp.sample(types.ModelInput.from_ints(ids), 1,
                                          types.SamplingParams(max_tokens=1, temperature=0.0),
                                          include_prompt_logprobs=True, topk_prompt_logprobs=20,
                                          prompt_logprobs_last_n=1).result(), "score20")
    top = [(int(t), float(lp)) for t, lp in r.topk_prompt_logprobs[-1]]
    return {"logprob_correct": float(r.prompt_logprobs[-1]), "top20": top}


def all_examples():
    """(key, index, example) for the 736 first-batch examples of note 24 and the edits."""
    out = []
    for key, (conds, ds) in sorted(fbs.all_batches().items()):
        out += [(key, i, e) for i, e in enumerate(fbs.first_batch(conds, ds))]
    out += [(f"edit_{n}", 0, fn()) for n, fn in EDITS.items()]
    return out


def topk():
    f = OUT / "topk20.json"
    T = json.loads(f.read_text()) if f.exists() else {}
    import tinker
    log = tl.RunLog(OUT, append=True)
    sc = tinker.ServiceClient()
    status, detail = "errored", ""
    try:
        samp = tl.retry(log, lambda: sc.create_sampling_client(base_model=MODEL_ID).result(), "sampling_client")
        todo = [(k, i, e) for k, i, e in all_examples() if f"{k}|{i}" not in T]
        with ThreadPoolExecutor(8) as pool:
            rows = list(pool.map(lambda x: score20(log, samp, x[2]), todo))
        for (k, i, e), r in zip(todo, rows):
            T[f"{k}|{i}"] = r
        f.write_text(json.dumps(T))
        print(f"[topk] scored {len(todo)}, total {len(T)}", flush=True)
        status, detail = "success", "outlier_example topk"
    finally:
        try:
            sc.close(status, detail=detail).result()
        except Exception as ex:  # noqa: BLE001
            log.error("close", ex, 0, False)
        log.close()


# ---------------------------------------------------------------- analysis

def letter_probs(top20):
    """Probability of each letter from the top 20 (spaced and bare tokens both count)."""
    P = {L: 0.0 for L in tp.LETTERS}
    for t, lp in top20:
        s = tp.TOK.decode([t])
        if s.strip() in P and len(s.strip()) == 1 and s.strip() == s.lstrip():
            P[s.strip()] += math.exp(lp)
    return P


def describe(e, row):
    f = e.tables["A"]
    c, x = 1, f[e.path[0]]
    while x != e.path[0]:
        x, c = f[x], c + 1
    P = letter_probs(row["top20"])
    # probability of f^j(s) for j = 0..k+1 (iterates past k can coincide with earlier ones)
    it = [e.path[0]]
    for _ in range(e.k + 1):
        it.append(f[it[-1]])
    order = _line_order(e)
    top = max(P, key=P.get)
    return {"k": e.k, "path": "".join(e.path), "answer": e.answer,
            "loss_untuned": -row["logprob_correct"], "p_answer": math.exp(row["logprob_correct"]),
            "top_letter": top, "p_top_letter": P[top],
            "top_letter_hop": e.path.index(top) if top in e.path else None,
            "p_hop": [P[L] for L in it], "letter_mass_top20": sum(P.values()),
            "n_fixed_points": sum(f[y] == y for y in tp.LETTERS), "cycle_len_start": c,
            "fixed_points": [y for y in tp.LETTERS if f[y] == y],
            "line_of_hop": [order.index(L) for L in e.path[:-1]],
            "fixed_point_lines": [i for i, x in enumerate(order) if f[x] == x],
            "start_line_fixed_neighbours": sum(0 <= order.index(e.path[0]) + d < 26 and
                                               f[order[order.index(e.path[0]) + d]] == order[order.index(e.path[0]) + d]
                                               for d in (-1, 1)),
            "n_tokens": len(tp.prompt_tokens(e))}


def analyze():
    TK = json.loads((OUT / "topk20.json").read_text())
    # population of 736 first-batch examples
    pop = []
    for key, i, e in all_examples():
        if key.startswith("edit_"):
            continue
        pop.append({"key": key, "idx": i, **describe(e, TK[f"{key}|{i}"])})
    loss_pop = sorted(p["loss_untuned"] for p in pop)

    def pct(v):
        return sum(x < v for x in loss_pop) / len(loss_pop)
    b24 = [p for p in pop if p["key"] == "mix_d24"]
    T = {"notes": "Shares are of squared ||Delta B||_F over layers 0-23 (lm_head excluded). grad_norm = "
                  "||Delta B||_F / lr_eff (SGD mode, first step, a gradient norm of the summed loss).",
         "n_population": len(pop), "batch24": b24, "readouts": {}}
    R = {}
    for f in sorted(RO.glob("*.json")):
        r = json.loads(f.read_text())
        st = r["stats"]
        p, pa, pm = fbs.profile(st), fbs.profile(st, "attn"), fbs.profile(st, "mlp")
        tot = sum(p)
        S, pre = fbs.share(p)
        by_mod = {}
        for x in st["rows"]:
            if x["layer"] is not None and x["layer"] in PRE:
                by_mod[x["module"]] = by_mod.get(x["module"], 0.0) + x["B_fro"] ** 2
        e = tp.Example(**r["example"])
        spec = r["spec"]
        row = TK.get(f"{spec[1]}_d{spec[2]}|{spec[3]}" if spec[0] == "batch" else f"edit_{spec[1]}|0")
        R[r["tag"]] = {"spec": spec, "path": "".join(e.path), "k": e.k,
                       "loss_train_forward": r["example_loss"], "loss_sum_metric": r["fb_metrics"].get("loss:sum"),
                       "S": S, "prelude_share": pre, "coda_share": 1 - S - pre,
                       "grad_norm": math.sqrt(tot) / LR_EFF,
                       "prelude_grad_norm": math.sqrt(sum(p[i] for i in PRE)) / LR_EFF,
                       "loop_grad_norm": math.sqrt(sum(p[i] for i in LOOP)) / LR_EFF,
                       "coda_grad_norm": math.sqrt(sum(p[i] for i in range(18, 24))) / LR_EFF,
                       "prelude_grad_norm_attn": math.sqrt(sum(pa[i] for i in PRE)) / LR_EFF,
                       "prelude_grad_norm_mlp": math.sqrt(sum(pm[i] for i in PRE)) / LR_EFF,
                       "attn_frac_of_prelude": sum(pa[i] for i in PRE) / sum(p[i] for i in PRE),
                       "prelude_share_attn": fbs.share(pa)[1], "prelude_share_mlp": fbs.share(pm)[1],
                       "layer_share": [x / tot for x in p],
                       "layer_grad_norm": [math.sqrt(x) / LR_EFF for x in p],
                       "prelude_by_module_frac": {m: v / sum(by_mod.values()) for m, v in sorted(by_mod.items())},
                       "M": sum(p[i] for i in range(10, 14)) / sum(p[i] for i in LOOP),
                       "seconds": r["seconds"],
                       "untuned": describe(e, row) if row else None}
        if row:
            R[r["tag"]]["untuned"]["loss_percentile_of_736"] = pct(R[r["tag"]]["untuned"]["loss_untuned"])
    T["readouts"] = R
    # comparison rows from note 24 (whole batches and the bisection parts)
    N24 = json.loads(Path("artifacts/first_batch_share/tables.json").read_text())
    T["note24"] = {"normal_batches": {q: [N24["normal_batches"][f"{q}_min"], N24["normal_batches"][f"{q}_max"]]
                                      for q in ("prelude_grad_norm", "loop_grad_norm", "grad_norm", "S",
                                                "prelude_share")},
                   **{t: {q: N24["items"][t][q] for q in ("prelude_grad_norm", "loop_grad_norm", "grad_norm", "S",
                                                          "prelude_share")}
                      for t in ("mix_d24", "mix_d24_rep", "d24_part_0_15", "d24_part_0_7", "d24_part_8_11")},
                   "bisection_lower_bound_12_15": {q: N24["bisection"][q]["lower_bound_part_12_15"]
                                                   for q in ("prelude_grad_norm", "loop_grad_norm", "grad_norm")}}
    # the four single examples against the bisection bound: triangle inequality on the sum of 12..15
    four = [f"d24_ex{i}" for i in (12, 13, 14, 15)]
    if all(t in R for t in four):
        T["sum_of_four"] = {q: sum(R[t][q] for t in four) for q in ("prelude_grad_norm", "loop_grad_norm", "grad_norm")}
        T["cosines_attn"] = attn_cosines(list(R))
    # population summaries
    T["population"] = {"loss_quantiles": {q: loss_pop[int(q * (len(loss_pop) - 1))] for q in (0.5, 0.9, 0.99)},
                       "n_fixed_points_hist": hist([p["n_fixed_points"] for p in pop]),
                       "top_letter_hop_hist_k3": hist([p["top_letter_hop"] for p in pop if p["k"] == 3]),
                       "highest_loss": sorted(pop, key=lambda p: -p["loss_untuned"])[:12],
                       "n_start_line_between_two_fixed_point_lines": [
                           [p["key"], p["idx"]] for p in pop if p["start_line_fixed_neighbours"] == 2],
                       "n_with_4_fixed_points": [[p["key"], p["idx"]] for p in pop if p["n_fixed_points"] == 4],
                       "n_higher_loss_than_ex15": sum(p["loss_untuned"] > b24[15]["loss_untuned"] for p in pop)}
    (OUT / "tables.json").write_text(json.dumps(T, indent=1))
    for t, v in R.items():
        u = v["untuned"] or {}
        print(f"{t:22s} {v['path']:6s} loss {v['loss_train_forward']:.3f} S {v['S']:.3f} pre {v['prelude_share']:.3f} "
              f"g {v['grad_norm']:.0f} gpre {v['prelude_grad_norm']:.0f} (attn {v['prelude_grad_norm_attn']:.0f} "
              f"mlp {v['prelude_grad_norm_mlp']:.0f}) gloop {v['loop_grad_norm']:.0f} "
              f"top {u.get('top_letter')} hop {u.get('top_letter_hop')} p {u.get('p_top_letter', float('nan')):.3f}")
    for k in ("sum_of_four", "cosines_attn"):
        if k in T:
            print(k, json.dumps(T[k]))
    plot(T)
    return T


def hist(v):
    H = {}
    for x in v:
        H[str(x)] = H.get(str(x), 0) + 1
    return dict(sorted(H.items()))


def attn_cosines(tags):
    """Cosine between examples' attention B (layers 0-5 and 6-17), from the scratchpad copies."""
    import numpy as np
    V = {}
    for t in tags:
        f = SCRATCH / "attnB" / f"{t}.npz"
        if not f.exists():
            continue
        z = np.load(f)
        V[t] = {g: np.concatenate([z[k].ravel() for k in sorted(z.files) if int(k.split("|")[0]) in rng])
                for g, rng in (("prelude", PRE), ("loop", LOOP))}
    out = {}
    ts = sorted(V)
    for i, a in enumerate(ts):
        for b in ts[i + 1:]:
            out[f"{a}~{b}"] = {g: float(V[a][g] @ V[b][g] / (np.linalg.norm(V[a][g]) * np.linalg.norm(V[b][g])))
                               for g in ("prelude", "loop")}
    return out


def plot(T):
    R = T["readouts"]
    if not R:
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mlstyle import mpl as ms
    ms.use("blog")
    fig, ax = plt.subplots(figsize=(7.2, 3.9))
    ax.axvspan(5.5, 17.5, color="#16181d", alpha=0.06, lw=0)
    focus = [LABELS[t] for t in HIGHLIGHT]
    other = "Five other single examples"
    col = ms.emphasis(focus + [other], focus)
    for t in R:
        name = LABELS[t] if t in HIGHLIGHT else other
        ax.plot(range(24), R[t]["layer_grad_norm"], lw=1.9 if t in HIGHLIGHT else 1.0, color=col[name],
                zorder=3 if t in HIGHLIGHT else 2)
    ax.set_yscale("log")
    ax.set_xlabel("Layer (shaded: looped layers 6 to 17)")
    ms.titles(ax, PLOT_TITLE, ylabel="Gradient norm of the layer's B", key=col)
    ms.save(fig, str(OUT / "layer_grad_norm"))
    plt.close(fig)


LABELS = {"d24_ex15": "Example 15 (r j m p)", "ex15_no_fixed_points": "Example 15, fixed points removed",
          "ex15_shuffled_lines": "Example 15, table lines reordered"}
HIGHLIGHT = ["d24_ex15", "ex15_no_fixed_points", "ex15_shuffled_lines"]
PLOT_TITLE = "One example has a large gradient in the early layers"


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    what = sys.argv[1:2]
    if what == ["topk"]:
        topk()
    elif what == ["readout"]:
        tags = sys.argv[2:] or list(ITEMS)
        run_items({t: ITEMS[t] for t in tags})
    elif what == ["analyze"]:
        analyze()
    else:
        sys.exit(__doc__)

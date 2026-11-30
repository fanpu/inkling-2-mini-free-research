"""Run-to-run numerical jitter of the untuned model's forward pass, by hop count.

For each condition (main pointer chasing with k in {1,2,3,4,6}, and the one-table
reverse-lookup control) take N fixed prompts from seed JITTER_SEED (not the eval
seed 2026). Each prompt is "...Answer: <correct>" as in note 06. The same request is
sent R times as separate calls. Each call is a sampling request with max_tokens=1,
temperature 0, a fixed sampling seed, and prompt logprobs with the top-20 at the
answer position.

Three modes, run one after the other:
  last1  prompt_logprobs_last_n=1. Only the answer position is scored, so the server
         may serve the prefix from its prefix cache (see prompt_cache_hit_tokens).
  full   no prompt_logprobs_last_n. Every prompt position is scored, which needs
         logits at every position. This is the mode meant to force a full prefill.

  burst  like last1, but on fresh prompts from seed BURST_SEED, and the R repeats of a
         prompt are submitted at the same moment as R concurrent futures. The prompt is
         cold, so the repeats can miss the prefix cache and share or split batches.

In last1 and full, repeats are interleaved: pass r sends every prompt once (in a
shuffled order) before pass r+1 starts. Raw responses are saved after each pass (or
each prompt in burst mode), and a rerun resumes.

Outputs in artifacts/forward_jitter/: raw_<mode>.json, tables.json, jitter.png,
sdk_log.txt, errors.json.

Usage:
  .venv/bin/python scripts/18_forward_jitter.py run [N] [R]
  .venv/bin/python scripts/18_forward_jitter.py analyze
"""
import json, logging, math, random, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import task_pointer as tp  # noqa: E402

MODEL_ID = "thinkingmachines/Inkling-2-Mini:peft:65536:free"
assert MODEL_ID == "thinkingmachines/Inkling-2-Mini:peft:65536:free"
assert tp.MODEL_ID == MODEL_ID
OUT = Path("artifacts/forward_jitter")
JITTER_SEED = 7  # not 2026, which is reserved for eval
BURST_SEED = 8   # fresh prompts for burst mode, so they are not in the prefix cache
SAMPLE_SEED = 0  # fixed sampling seed so the requests are identical
TOPK = 20
MAX_IN_FLIGHT = 4
MODES = ("last1", "full", "burst")
MODE_SEED = {"last1": JITTER_SEED, "full": JITTER_SEED, "burst": BURST_SEED}
CONDS = [("main", 1), ("main", 2), ("main", 3), ("main", 4), ("main", 6), ("reverse", 1)]

ERRORS = []
COUNTS = {"requests": 0, "failed_attempts": 0}


def cond_name(variant, k):
    return f"k{k}" if variant == "main" else "reverse"


def examples(n, seed):
    out = {}
    for variant, k in CONDS:
        if variant == "main":
            exs = tp.generate(n, k, seed=seed, variant="main")
        else:
            exs = tp.generate_control(n, seed, "reverse")
        out[cond_name(variant, k)] = exs
    return out


def scored_ids(e):
    return tp.prompt_tokens(e, prefill=True) + [tp.LETTER_TOKENS[e.answer]]


# ---------------------------------------------------------------- run

class _Filter(logging.Filter):
    KEYS = ("429", "rate", "limit", "retry", "retrying", "fail", "error", "throttl", "try_again")

    def filter(self, rec):
        return any(k in rec.getMessage().lower() for k in self.KEYS)


def setup_logging():
    h = logging.FileHandler(OUT / "sdk_log.txt", mode="a")
    h.setLevel(logging.DEBUG)
    h.addFilter(_Filter())
    h.setFormatter(logging.Formatter("%(asctime)s %(name)s %(levelname)s %(message)s"))
    lg = logging.getLogger("tinker")
    lg.setLevel(logging.DEBUG)
    lg.addHandler(h)


def call(fn, what):
    import tinker
    delay = 5.0
    for attempt in range(6):
        COUNTS["requests"] += 1
        try:
            return fn()
        except Exception as e:  # noqa: BLE001
            COUNTS["failed_attempts"] += 1
            ERRORS.append({"what": what, "attempt": attempt, "time": time.time(),
                           "type": type(e).__name__, "error": str(e)[:2000]})
            if isinstance(e, tinker.BadRequestError):
                raise
            print(f"[error] {what} attempt {attempt}: {type(e).__name__}: {str(e)[:300]}", flush=True)
            time.sleep(delay)
            delay = min(delay * 2, 120)
    raise RuntimeError(f"giving up on {what}")


def request(s, ids, mode):
    """Submit one request and return its future. Identical arguments every time."""
    from tinker import types
    kw = dict(include_prompt_logprobs=True, topk_prompt_logprobs=TOPK)
    if mode in ("last1", "burst"):
        kw["prompt_logprobs_last_n"] = 1
    params = types.SamplingParams(max_tokens=1, temperature=0.0, seed=SAMPLE_SEED)
    return s.sample(types.ModelInput.from_ints(ids), 1, params, **kw)


def one_call(s, ids, mode, what):
    t = time.time()
    r = call(lambda: request(s, ids, mode).result(), what)
    return to_rec(r, mode, t)


def to_rec(r, mode, t):
    top = r.topk_prompt_logprobs[-1]
    rec = {
        "t_start": t, "t_end": time.time(),
        "lp_correct": float(r.prompt_logprobs[-1]),
        "top_ids": [int(a) for a, _ in top], "top_lps": [float(b) for _, b in top],
        "sampled_token": int(r.sequences[0].tokens[0]),
        "prompt_cache_hit_tokens": int(getattr(r, "prompt_cache_hit_tokens", -1)),
    }
    if mode == "full":
        rec["prompt_lps"] = [None if v is None else float(v) for v in r.prompt_logprobs]
    return rec


def run(n, R):
    import tinker
    OUT.mkdir(parents=True, exist_ok=True)
    setup_logging()
    t0 = time.time()
    sc = tinker.ServiceClient()
    try:
        s = call(lambda: sc.create_sampling_client(base_model=MODEL_ID).result(),
                 "create_sampling_client")
        assert s.get_base_model() == MODEL_ID or MODEL_ID.startswith(s.get_base_model())
        for mode in MODES:
            exs = examples(n, MODE_SEED[mode])
            path = OUT / f"raw_{mode}.json"
            raw = json.loads(path.read_text()) if path.exists() else {
                "meta": {"model": MODEL_ID, "mode": mode, "prompt_seed": MODE_SEED[mode],
                         "sample_seed": SAMPLE_SEED, "topk": TOPK, "n": n, "R": R},
                "prompts": {c: [{"i": i, "answer": e.answer, "answer_token": tp.LETTER_TOKENS[e.answer],
                                 "path": e.path, "n_tokens": len(scored_ids(e)) - 1,
                                 "prompt": e.prompt, "repeats": []}
                                for i, e in enumerate(es)] for c, es in exs.items()}}
            jobs = [(c, i) for c in exs for i in range(n)]
            if mode == "burst":
                for c, i in jobs:
                    p = raw["prompts"][c][i]
                    if len(p["repeats"]) >= R:
                        continue
                    ids = scored_ids(exs[c][i])
                    t = time.time()
                    futs = [request(s, ids, mode) for _ in range(R)]
                    COUNTS["requests"] += R
                    recs = []
                    for r, f in enumerate(futs):
                        try:
                            rec = to_rec(f.result(), mode, t)
                        except Exception as e:  # noqa: BLE001
                            COUNTS["failed_attempts"] += 1
                            ERRORS.append({"what": f"burst {c} #{i} r{r}", "type": type(e).__name__,
                                           "error": str(e)[:2000], "time": time.time()})
                            rec = one_call(s, ids, mode, f"burst-retry {c} #{i} r{r}")
                            rec["retried"] = True
                        rec["repeat"] = r
                        recs.append(rec)
                    p["repeats"] = recs
                    path.write_text(json.dumps(raw))
                print(f"[burst] done ({time.time()-t0:.0f}s, {COUNTS['requests']} requests, "
                      f"{COUNTS['failed_attempts']} failed)", flush=True)
                continue
            for r in range(R):
                todo = [(c, i) for c, i in jobs if len(raw["prompts"][c][i]["repeats"]) <= r]
                if not todo:
                    continue
                random.Random(f"order-{mode}-{r}").shuffle(todo)

                def work(ci):
                    c, i = ci
                    e = exs[c][i]
                    return ci, one_call(s, scored_ids(e), mode, f"{mode} r{r} {c} #{i}")

                with ThreadPoolExecutor(MAX_IN_FLIGHT) as pool:
                    for (c, i), rec in pool.map(work, todo):
                        rec["repeat"] = r
                        raw["prompts"][c][i]["repeats"].append(rec)
                path.write_text(json.dumps(raw))
                print(f"[{mode}] pass {r+1}/{R} done ({time.time()-t0:.0f}s, "
                      f"{COUNTS['requests']} requests, {COUNTS['failed_attempts']} failed)", flush=True)
    finally:
        try:
            f = sc.close("success")
            if hasattr(f, "result"):
                f.result()
        except Exception as e:  # noqa: BLE001
            print("close failed:", type(e).__name__, flush=True)
        (OUT / "errors.json").write_text(json.dumps(ERRORS, indent=1))
    print(json.dumps({"requests_incl_retries": COUNTS["requests"],
                      "failed_attempts": COUNTS["failed_attempts"],
                      "wall_seconds": round(time.time() - t0)}))


# ---------------------------------------------------------------- analysis

def q(xs, p):
    return float(np.quantile(np.asarray(xs, float), p))


def per_prompt(p):
    reps = p["repeats"]
    lp = np.array([x["lp_correct"] for x in reps], float)
    # top-2 margin: log p(top1) - log p(top2) equals the logit difference exactly.
    m12 = np.array([x["top_lps"][0] - x["top_lps"][1] for x in reps], float)
    # correct-token margin: log p(correct) - max over other tokens in the top 20.
    mc = []
    for x in reps:
        others = [lp_ for t, lp_ in zip(x["top_ids"], x["top_lps"]) if t != p["answer_token"]]
        mc.append(x["lp_correct"] - max(others))
    mc = np.array(mc, float)
    first = reps[0]
    ident_lp = all(x["lp_correct"] == first["lp_correct"] for x in reps)
    ident_top = all(x["top_ids"] == first["top_ids"] and x["top_lps"] == first["top_lps"]
                    for x in reps)
    top1_same = len({x["top_ids"][0] for x in reps}) == 1
    out = {
        "R": len(reps), "n_tokens": p["n_tokens"],
        "mean_lp": float(lp.mean()),
        "sd_lp": float(lp.std(ddof=1)), "range_lp": float(lp.max() - lp.min()),
        "mean_m12": float(m12.mean()), "sd_m12": float(m12.std(ddof=1)),
        "range_m12": float(m12.max() - m12.min()),
        "mean_mc": float(mc.mean()), "sd_mc": float(mc.std(ddof=1)),
        "range_mc": float(mc.max() - mc.min()),
        # max over the top-20 vector of the per-token range (tokens present in every repeat)
        "bit_identical_lp": ident_lp, "bit_identical_top20": ident_top,
        "top1_token_stable": top1_same,
        "distinct_lp_values": len({x["lp_correct"] for x in reps}),
        "cache_hit_tokens": [x["prompt_cache_hit_tokens"] for x in reps],
    }
    common = set(first["top_ids"])
    for x in reps[1:]:
        common &= set(x["top_ids"])
    rng_tok = []
    for t in common:
        v = [x["top_lps"][x["top_ids"].index(t)] for x in reps]
        rng_tok.append(max(v) - min(v))
    out["max_range_top20"] = float(max(rng_tok)) if rng_tok else None
    if "prompt_lps" in first:
        P = np.array([[np.nan if v is None else v for v in x["prompt_lps"]] for x in reps], float)
        sd_pos = np.nanstd(P, axis=0, ddof=1)
        sd_pos = sd_pos[~np.isnan(sd_pos)]
        out["full_prompt_median_sd_over_positions"] = float(np.median(sd_pos))
        out["full_prompt_max_sd_over_positions"] = float(np.max(sd_pos))
        out["full_prompt_frac_positions_identical"] = float(np.mean(sd_pos == 0))
    return out


def summarise(rows):
    s = {"n_prompts": len(rows),
         "n_tokens_min": min(r["n_tokens"] for r in rows),
         "n_tokens_max": max(r["n_tokens"] for r in rows),
         "n_tokens_median": q([r["n_tokens"] for r in rows], 0.5),
         "frac_bit_identical_lp": float(np.mean([r["bit_identical_lp"] for r in rows])),
         "frac_bit_identical_top20": float(np.mean([r["bit_identical_top20"] for r in rows])),
         "frac_top1_stable": float(np.mean([r["top1_token_stable"] for r in rows])),
         "median_mean_lp": q([r["mean_lp"] for r in rows], 0.5),
         "median_mean_m12": q([r["mean_m12"] for r in rows], 0.5),
         "cache_hit_tokens_seen": sorted({c for r in rows for c in r["cache_hit_tokens"]})}
    for key in ("sd_lp", "range_lp", "sd_m12", "range_m12", "sd_mc", "range_mc", "max_range_top20",
                "full_prompt_median_sd_over_positions"):
        vals = [r[key] for r in rows if r.get(key) is not None]
        if vals:
            s[f"{key}_median"] = q(vals, 0.5)
            s[f"{key}_p90"] = q(vals, 0.9)
    return s


def regress(rows_by_cond):
    """OLS of log10(sd_lp) on log10(1 - p) and condition dummies (k1 baseline).

    1 - p is the probability mass off the correct token. Prompts with sd = 0 are
    dropped and counted. This is descriptive only, with 20 prompts per condition."""
    X, y, names, dropped = [], [], [c for c in rows_by_cond if c != "k1"], 0
    for c, rows in rows_by_cond.items():
        for r in rows:
            if r["sd_lp"] <= 0:
                dropped += 1
                continue
            off = max(1 - math.exp(r["mean_lp"]), 1e-12)
            X.append([1.0, math.log10(off)] + [1.0 if c == n_ else 0.0 for n_ in names])
            y.append(math.log10(r["sd_lp"]))
    X, y = np.array(X), np.array(y)
    if len(y) < len(names) + 5:
        return {"n": int(len(y)), "dropped_sd0": dropped, "note": "too few nonzero SDs to fit"}
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    dof = len(y) - X.shape[1]
    s2 = float(resid @ resid / dof)
    se = np.sqrt(np.diag(s2 * np.linalg.inv(X.T @ X)))
    labels = ["intercept", "log10(1-p)"] + [f"cond={n_}" for n_ in names]
    return {"n": int(len(y)), "dropped_sd0": dropped,
            "coef": {l: float(b) for l, b in zip(labels, beta)},
            "se": {l: float(e) for l, e in zip(labels, se)}}


def figure(per_all, path):
    """One panel per mode: max minus min over repeats of the correct-token logprob,
    against its mean, one dot per prompt, coloured by condition. A linear y-axis, so
    a spread of exactly zero is drawn at zero."""
    import matplotlib.pyplot as plt
    from mlstyle import figsize
    from mlstyle import mpl as ms
    ms.use("blog")
    modes = [m for m in MODES if m in per_all]
    conds = list(per_all[modes[0]])
    nice = {c: ("Reverse lookup" if c == "reverse" else
                f"{c[1:]} hop" + ("" if c == "k1" else "s")) for c in conds}
    colors = ms.color_map(conds)
    fig, axes = plt.subplots(1, len(modes), figsize=figsize("blog_wide", ncols=len(modes)),
                             sharey=True)
    axes = np.atleast_1d(axes)
    heads = {"last1": "Answer position only", "full": "Whole prompt scored",
             "burst": "Repeats sent at once, cold prompts"}
    for ax, m in zip(axes, modes):
        for c in conds:
            rows = per_all[m][c]
            ms.dots(ax, [r["mean_lp"] for r in rows], [r["range_lp"] for r in rows], colors[c],
                    scale=0.8)
        ax.set_xlabel("Mean log-probability of the correct token")
        last = m == modes[-1]
        ms.titles(ax, heads[m], ylabel="Max minus min over 8 repeats" if m == modes[0] else None,
                  key={nice[c]: colors[c] for c in conds} if last else None)
    allr = [r["range_lp"] for m in modes for c in conds for r in per_all[m][c]]
    if max(allr) == 0:
        axes[0].set_ylim(-1e-3, 1e-3)
        title = "Every prompt gave bit-identical log-probabilities on all 8 repeats"
    else:
        title = "Repeat-to-repeat spread of the correct-token log-probability"
    ms.fig_titles(fig, title)
    ms.save(fig, str(path))
    plt.close(fig)


def analyze():
    tables = {}
    per_all = {}
    for mode in MODES:
        path = OUT / f"raw_{mode}.json"
        if not path.exists():
            continue
        raw = json.loads(path.read_text())
        per = {c: [per_prompt(p) for p in ps if len(p["repeats"]) >= 2]
               for c, ps in raw["prompts"].items()}
        per_all[mode] = per
        tables[mode] = {"by_condition": {c: summarise(rows) for c, rows in per.items()},
                        "regression_log_sd_lp": regress(per), "meta": raw["meta"],
                        "per_prompt": per}
    # Cross-mode check: does the mean logprob agree between modes, and the bit patterns?
    if "last1" in per_all and "full" in per_all:
        raw_a = json.loads((OUT / "raw_last1.json").read_text())
        raw_b = json.loads((OUT / "raw_full.json").read_text())
        diffs = []
        for c in raw_a["prompts"]:
            for pa, pb in zip(raw_a["prompts"][c], raw_b["prompts"][c]):
                a = np.mean([x["lp_correct"] for x in pa["repeats"]])
                b = np.mean([x["lp_correct"] for x in pb["repeats"]])
                diffs.append(abs(a - b))
        tables["cross_mode_abs_diff_mean_lp"] = {"median": q(diffs, .5), "p90": q(diffs, .9),
                                                 "max": float(max(diffs))}
    (OUT / "tables.json").write_text(json.dumps(tables, indent=1))
    for mode, t in tables.items():
        if not isinstance(t, dict) or "by_condition" not in t:
            continue
        print(f"== {mode}")
        for c, s in t["by_condition"].items():
            print(f"{c:8s} tok {s['n_tokens_min']}-{s['n_tokens_max']} "
                  f"ident {s['frac_bit_identical_lp']:.2f} meanlp {s['median_mean_lp']:.2f} "
                  f"sd_lp med {s['sd_lp_median']:.2e} p90 {s['sd_lp_p90']:.2e} "
                  f"range med {s['range_lp_median']:.2e} p90 {s['range_lp_p90']:.2e} "
                  f"sd_m12 med {s['sd_m12_median']:.2e} p90 {s['sd_m12_p90']:.2e} "
                  f"cache {s['cache_hit_tokens_seen'][:6]}")
        print(json.dumps(t["regression_log_sd_lp"]))
    if "cross_mode_abs_diff_mean_lp" in tables:
        print("cross-mode", tables["cross_mode_abs_diff_mean_lp"])
    figure(per_all, OUT / "jitter")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "run"
    if cmd == "run":
        run(int(sys.argv[2]) if len(sys.argv) > 2 else 20, int(sys.argv[3]) if len(sys.argv) > 3 else 8)
    elif cmd == "analyze":
        analyze()
    else:
        raise SystemExit(cmd)

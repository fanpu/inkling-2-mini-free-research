"""Error modes of pointer chasing by hop count, for the untuned model and a k = 4 adapter.

Note 19 found that the late loss spikes of a converged k = 4 adapter come from rare examples
answered with f^3(start), one hop short. This script asks whether "one hop short" is the
dominant error in general, and how the error distribution depends on k and on training.

  gen      300 fresh examples for each k in 1..6 (generator seed SEED, not the eval seed 2026
           and not the training seeds 1_000_000 + step of data seed 1)
  sample   for each model and k, one sampler request per example. The prompt is the prefilled
           prompt plus the correct answer token, so prompt_logprobs gives the exact
           log-probability of the answer and topk_prompt_logprobs the top 20 tokens at the
           answer position (the same scoring as note 19 and train_lib.score). One JSONL line per
           example, so a relaunch skips finished examples.
             base   the untuned model
             regen  the regenerated k = 4 step-150 state (data seed 1, SGD mode), saved once for
                    sampling. Its sampler path is kept in sampler_path.json for relaunches.
           Before the regen run, the step-185 example of note 19 is scored and must reproduce
           note 19's answer log-probability exactly (the sampler is deterministic, note 16).
  analyze  tables.json and one figure

Every call uses the free-tier model ID. Forward sampling only, no updates, no adapter export.
One ServiceClient per invocation, closed at the end.
Outputs: artifacts/error_modes/
"""
import json, math, sys, time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import train_lib as tl  # noqa: E402
import task_pointer as tp  # noqa: E402

MODEL_ID = "thinkingmachines/Inkling-2-Mini:peft:65536:free"
assert tl.MODEL_ID == MODEL_ID and tp.MODEL_ID == MODEL_ID, "free tier only (D-001)"
REGEN = "tinker://138b7104-a35d-5c26-8ee2-b89d87c4b041:train:0/weights/det_regen_s150-s150"
OUT = Path("artifacts/error_modes")
RAW = OUT / "raw"
KS = (1, 2, 3, 4, 5, 6)
N = 300
SEED = 23023
assert SEED != tl.EVAL_SEED and not (1_000_000 <= SEED < 2_000_000)
MODELS = ("base", "regen")
MAX_IN_FLIGHT = 8
TOPK = 20
NOTE19_TOPK = Path("artifacts/batch185/topk.json")


# ---------------------------------------------------------------- data

def examples(k):
    return tp.generate(N, k, SEED)


def iterates(e, upto):
    """f^0(start), ..., f^upto(start)."""
    f = e.tables["A"]
    p = [e.path[0]]
    for _ in range(upto):
        p.append(f[p[-1]])
    assert p[: e.k + 1] == e.path
    return p


def gen():
    OUT.mkdir(parents=True, exist_ok=True)
    f = OUT / "examples.json"
    rows = []
    for k in KS:
        for i, e in enumerate(examples(k)):
            it = iterates(e, k + 1)
            cyc = iterates(e, 26)
            c = cyc[1:].index(cyc[0]) + 1          # cycle length of f through the start
            rows.append({"k": k, "idx": i, "answer": e.answer, "iterates": "".join(it),
                         "cycle": "".join(cyc[:c]), "cycle_len": c,
                         "fk1_is_start": it[k + 1] == it[0]})
    f.write_text(json.dumps(rows))
    print(f"[gen] {len(rows)} examples", flush=True)
    return rows


# ---------------------------------------------------------------- Tinker

def request(S, samp, ids, what):
    from tinker import types
    r = tl.retry(S.log, lambda: samp.sample(
        types.ModelInput.from_ints(ids), 1, types.SamplingParams(max_tokens=1, temperature=0.0),
        include_prompt_logprobs=True, topk_prompt_logprobs=TOPK,
        prompt_logprobs_last_n=1).result(timeout=600), what)
    return float(r.prompt_logprobs[-1]), [[int(t), float(lp)] for t, lp in r.topk_prompt_logprobs[-1]]


class Session:
    def __init__(self):
        RAW.mkdir(parents=True, exist_ok=True)
        self.log = tl.RunLog(OUT, append=True)

    def __enter__(self):
        import tinker
        self.sc = tinker.ServiceClient()
        return self

    def __exit__(self, et, ev, tb):
        status, detail = ("success", "error modes probe") if et is None else ("errored", f"{et.__name__}: {ev}"[:500])
        try:
            self.sc.close(status, detail=detail).result()
        except Exception as e:  # noqa: BLE001
            self.log.error("close", e, 0, False)
        self.log.close()
        return False


def regen_sampler(S):
    pf = OUT / "sampler_path.json"
    if pf.exists():
        path = json.loads(pf.read_text())["path"]
    else:
        t0 = time.time()
        tc = tl.retry(S.log, lambda: S.sc.create_training_client_from_state(
            REGEN, base_model=MODEL_ID, user_metadata={"purpose": "error_modes"}).result(), "create_from_state")
        r = tl.retry(S.log, lambda: tc.save_weights_for_sampler(
            "error_modes_regen150", ttl_seconds=14 * 86400).result(), "save_for_sampler")
        path = r.path
        pf.write_text(json.dumps({"state": REGEN, "path": path, "saved": time.strftime("%Y-%m-%d %H:%M:%S")}))
        print(f"[regen] sampler weights saved in {time.time()-t0:.0f}s", flush=True)
    return tl.retry(S.log, lambda: S.sc.create_sampling_client(model_path=path).result(), "sampling_client")


def check_regen(S, samp):
    """Score note 19's step-185 index-1 example and compare with its stored log-probability."""
    cf = OUT / "regen_check.json"
    if cf.exists():
        return
    sys.path.insert(0, str(HERE))
    import importlib
    b = importlib.import_module("21_batch185_probe")
    e = b.batch(185)[1]
    ids = tp.prompt_tokens(e, prefill=True) + [tp.LETTER_TOKENS[e.answer]]
    lp, _ = request(S, samp, ids, "regen check")
    ref = next(t["lp_answer"] for t in json.loads(NOTE19_TOPK.read_text()) if t["step"] == 185 and t["idx"] == 1)
    cf.write_text(json.dumps({"example": "step 185 idx 1", "path": "".join(e.path), "lp_now": lp,
                              "lp_note19": ref, "equal": lp == ref}))
    print(f"[regen] check lp {lp!r} note 19 {ref!r}", flush=True)
    assert lp == ref, "sampler weights differ from note 19's step-150 weights"


def sample(models):
    with Session() as S:
        for m in models:
            if all(len(done(m, k)) == N for k in KS):
                print(f"[{m}] done", flush=True)
                continue
            if m == "base":
                samp = tl.retry(S.log, lambda: S.sc.create_sampling_client(base_model=MODEL_ID).result(), "sampling_client")
            else:
                samp = regen_sampler(S)
                check_regen(S, samp)
            for k in KS:
                have = done(m, k)
                exs = examples(k)
                todo = [i for i in range(N) if i not in have]
                if not todo:
                    continue
                t0 = time.time()
                f = open(RAW / f"{m}_k{k}.jsonl", "a")

                def one(i):
                    e = exs[i]
                    ids = tp.prompt_tokens(e, prefill=True) + [tp.LETTER_TOKENS[e.answer]]
                    lp, top = request(S, samp, ids, f"{m} k={k} {i}")
                    return {"idx": i, "answer": e.answer, "path": "".join(e.path), "lp_answer": lp, "top": top}

                with ThreadPoolExecutor(MAX_IN_FLIGHT) as pool:
                    for row in pool.map(one, todo):
                        f.write(json.dumps(row) + "\n")
                        f.flush()
                f.close()
                print(f"[{m}] k={k} {len(todo)} requests in {time.time()-t0:.0f}s", flush=True)


def done(m, k):
    f = RAW / f"{m}_k{k}.jsonl"
    if not f.exists():
        return {}
    out = {}
    for line in f.read_text().splitlines():
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        out[r["idx"]] = r
    return out


# ---------------------------------------------------------------- analysis

SPACE = {v: L for L, v in tp.LETTER_TOKENS.items()}                       # " x" tokens
BARE = {tp.TOK.encode_ordinary(L)[0]: L for L in tp.LETTERS}               # "x" tokens
assert all(len(tp.TOK.encode_ordinary(L)) == 1 for L in tp.LETTERS)


def wilson(x, n, z=1.959964):
    if n == 0:
        return [None, None]
    p = x / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [max(0.0, c - h), min(1.0, c + h)]


def role(letter, it, k):
    """Category of a wrong letter relative to the iterates f^0..f^{k+1}."""
    if letter is None:
        return "none"
    if letter == it[k - 1]:
        return "f^{k-1}"
    if letter == it[k + 1]:
        return "f^{k+1}"
    if letter in it[: k - 1]:
        return "other f^j"
    return "other letter"


CATS = ["f^{k-1}", "f^{k+1}", "other f^j", "other letter"]


def chance(k):
    """Shares if the wrong letter were uniform over the 25 other letters of the table."""
    return {"f^{k-1}": 1 / 25, "f^{k+1}": 1 / 25, "other f^j": (k - 1) / 25, "other letter": (24 - k) / 25}


def per_example(m, k, ex_meta):
    rows = done(m, k)
    assert len(rows) == N, (m, k, len(rows))
    out = []
    for i in range(N):
        r, meta = rows[i], ex_meta[(k, i)]
        it = meta["iterates"]
        assert r["path"] == it[: k + 1] and r["answer"] == it[k]
        letters, bare_mass, nonletter = {}, 0.0, 0.0
        for t, lp in r["top"]:
            p = math.exp(lp)
            if t in SPACE:
                letters[SPACE[t]] = letters.get(SPACE[t], 0.0) + p
            elif t in BARE:
                letters[BARE[t]] = letters.get(BARE[t], 0.0) + p
                bare_mass += p
            else:
                nonletter += p
        top_mass = sum(math.exp(lp) for _, lp in r["top"])
        greedy_id = r["top"][0][0]
        correct = greedy_id == tp.LETTER_TOKENS[r["answer"]]
        wrong = sorted(((p, L) for L, p in letters.items() if L != r["answer"]), reverse=True)
        top_wrong = wrong[0][1] if wrong else None
        mass_j = [letters.get(it[j], 0.0) for j in range(k + 2)]
        mass_j[k] = math.exp(r["lp_answer"])  # exact
        if meta["fk1_is_start"]:
            mass_j[k + 1] = float("nan")       # same letter as f^0, cannot be split
        path_letters = set(it[: k + 1]) | {it[k + 1]}
        cyc = meta["cycle"]
        top_wrong_j = cyc.index(top_wrong) if top_wrong and top_wrong in cyc else None  # hop index on the start's cycle
        top_letter = max(letters, key=letters.get) if letters else None   # the model's most likely letter
        top_letter_j = cyc.index(top_letter) if top_letter and top_letter in cyc else None
        out.append({
            "idx": i, "correct": correct, "cycle_len": meta["cycle_len"], "top_wrong_j": top_wrong_j,
            "top_letter": top_letter, "top_letter_j": top_letter_j, "lp_answer": r["lp_answer"], "fk1_is_start": meta["fk1_is_start"],
            "greedy_is_letter": greedy_id in SPACE or greedy_id in BARE,
            "top_wrong": top_wrong, "top_wrong_role": role(top_wrong, it, k),
            "top_wrong_p": wrong[0][0] if wrong else 0.0,
            "mass_j": mass_j,
            "mass_other_letters": sum(p for L, p in letters.items() if L not in path_letters),
            "mass_nonletter_top20": nonletter, "mass_bare_letter_tokens": bare_mass,
            "mass_outside_top20": max(0.0, 1.0 - top_mass),
            "answer_in_top20": any(t == tp.LETTER_TOKENS[r["answer"]] for t, _ in r["top"]),
            "n_path_letters_missing_top20": sum(it[j] not in letters for j in range(k + 2) if j != k),
        })
    return out


def shares(rows):
    n = len(rows)
    c = Counter(r["top_wrong_role"] for r in rows)
    return {"n": n, **{cat: {"count": c.get(cat, 0), "share": (c.get(cat, 0) / n) if n else None,
                             "ci95": wilson(c.get(cat, 0), n)} for cat in CATS + ["none"]}}


def analyze():
    ex_meta = {}
    for r in json.loads((OUT / "examples.json").read_text()):
        ex_meta[(r["k"], r["idx"])] = r
    T = {"state": REGEN, "seed": SEED, "n_per_k": N, "ks": list(KS), "topk": TOPK,
         "regen_check": json.loads((OUT / "regen_check.json").read_text()),
         "chance_shares": {str(k): chance(k) for k in KS}, "models": {}}
    for m in MODELS:
        T["models"][m] = {}
        for k in KS:
            rows = per_example(m, k, ex_meta)
            flagged = [r for r in rows if r["fk1_is_start"]]
            clean = [r for r in rows if not r["fk1_is_start"]]
            errs = [r for r in clean if not r["correct"]]
            nacc = sum(r["correct"] for r in rows)
            mean_mass = [sum(r["mass_j"][j] for r in clean) / len(clean) for j in range(k + 2)]
            d = {
                "n": len(rows), "n_flagged_fk1_is_start": len(flagged),
                "flagged_idx": [r["idx"] for r in flagged],
                "acc": nacc / len(rows), "acc_ci95": wilson(nacc, len(rows)),
                "mean_lp_answer": sum(r["lp_answer"] for r in rows) / len(rows),
                "n_greedy_not_letter": sum(not r["greedy_is_letter"] for r in rows),
                "errors_clean": shares(errs),
                "all_clean_strongest_wrong": shares(clean),
                "errors_greedy_is_letter": sum(r["greedy_is_letter"] for r in errs),
                "mean_mass_fj_clean": mean_mass,
                "mean_mass_other_letters_clean": sum(r["mass_other_letters"] for r in clean) / len(clean),
                "mean_mass_nonletter_top20": sum(r["mass_nonletter_top20"] for r in rows) / len(rows),
                "mean_mass_outside_top20": sum(r["mass_outside_top20"] for r in rows) / len(rows),
                "max_mass_outside_top20": max(r["mass_outside_top20"] for r in rows),
                "mean_mass_bare_letter_tokens": sum(r["mass_bare_letter_tokens"] for r in rows) / len(rows),
                "n_answer_not_in_top20": sum(not r["answer_in_top20"] for r in rows),
                "mean_path_letters_missing_top20": sum(r["n_path_letters_missing_top20"] for r in rows) / len(rows),
                "flagged_errors_top_wrong_is_start": sum((not r["correct"]) and r["top_wrong_role"] == "f^{k+1}"
                                                         for r in flagged),
                "flagged_errors": sum(not r["correct"] for r in flagged),
            }
            # hop index j of the top wrong letter on the start's cycle (unique j < cycle length),
            # over all errors including flagged ones, since j is well defined for every example
            allerr = [r for r in rows if not r["correct"]]
            hj = Counter("off cycle" if r["top_wrong_j"] is None else str(r["top_wrong_j"]) for r in allerr)
            d["errors_all_n"] = len(allerr)
            d["errors_all_top_wrong_j"] = dict(sorted(hj.items(), key=lambda kv: (len(kv[0]), kv[0])))
            # hop index of the most likely letter (correct ones have j = k), on examples whose cycle
            # through the start has at least JCOLS letters, so that f^0..f^7 are all distinct
            long_ = [r for r in rows if r["cycle_len"] >= JCOLS]
            d["n_cycle_ge_8"] = len(long_)
            d["acc_cycle_ge_8"] = sum(r["correct"] for r in long_) / len(long_)
            tl_ = Counter("off cycle" if r["top_letter_j"] is None else str(r["top_letter_j"]) for r in long_)
            d["top_letter_j_cycle_ge_8"] = dict(sorted(tl_.items(), key=lambda kv: (len(kv[0]), kv[0])))
            d["top_letter_is_answer"] = sum(r["top_letter_j"] == k for r in rows)
            d["n_cycle_len_le_4"] = sum(r["cycle_len"] <= 4 for r in rows)
            # mass-based: among errors, mean mass on f^{k-1} vs f^{k+1}
            if errs:
                d["errors_mean_mass_fkm1"] = sum(r["mass_j"][k - 1] for r in errs) / len(errs)
                d["errors_mean_mass_fkp1"] = sum(r["mass_j"][k + 1] for r in errs) / len(errs)
            T["models"][m][str(k)] = d
            (OUT / f"per_example_{m}_k{k}.json").write_text(json.dumps(rows))
    (OUT / "tables.json").write_text(json.dumps(T, indent=1))
    for m in MODELS:
        for k in KS:
            d = T["models"][m][str(k)]
            e = d["errors_clean"]
            print(f"{m:5s} k={k} acc {d['acc']:.3f} errs {e['n']:3d} "
                  + " ".join(f"{c}={e[c]['count']}" for c in CATS + ["none"])
                  + f" | flagged {d['n_flagged_fk1_is_start']} outside20 {d['mean_mass_outside_top20']:.4f}"
                  + " mass " + " ".join(f"{x:.3f}" for x in d["mean_mass_fj_clean"])
                  + f"\n      top-wrong hop index {d['errors_all_top_wrong_j']}", flush=True)
    plot(T)


JCOLS = 8  # columns j = 0..7, then one column for any other letter


def hop_shares(d):
    """Share of examples (cycle through the start of length >= 8) whose most likely letter is f^j, j = 0..7, and other."""
    c = d["top_letter_j_cycle_ge_8"]
    n = sum(c.values())
    v = [c.get(str(j), 0) / n for j in range(JCOLS)]
    return v + [1 - sum(v)]


def plot(T):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from mlstyle import figsize
    from mlstyle import mpl as ms
    ms.use("blog")
    fig, axes = plt.subplots(1, 2, figsize=figsize("blog_wide"), sharey=True)
    cols = [str(j) for j in range(JCOLS)] + ["Other"]
    for ax, m, ttl in ((axes[0], "base", "Untuned"), (axes[1], "regen", "Trained on four hops")):
        v = np.array([hop_shares(T["models"][m][str(k)]) for k in KS]).T * 100   # [col, row]
        ms.heatmap(ax, v, cols, [str(k) for k in KS], highlight=None)
        for r, k in enumerate(KS):   # outline the correct cell, j = k
            ax.add_patch(plt.Rectangle((k, r), 1, 1, fill=False, ec="#16181d", lw=1.6, zorder=6))
        ax.set_xlabel("Hop index j of the most likely letter")
        ms.titles(ax, ttl, ylabel="Hop count k asked for" if m == "base" else None)
    ms.fig_titles(fig, "Hop index of the most likely letter, as % of each row (correct cell outlined)")
    ms.save(fig, str(OUT / "error_modes"))


if __name__ == "__main__":
    what = sys.argv[1:] or ["gen", "sample", "analyze"]
    if "gen" in what:
        gen()
    if "sample" in what:
        sample([m for m in MODELS if m in what] or list(MODELS))
    if "analyze" in what:
        analyze()

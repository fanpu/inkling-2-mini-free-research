"""Why does the step-185 batch spike in nearly every replay?

Note 18 found that the batch of logged step 185 (train_batch(cfg, 184), data seed 1, k = 4,
batch 32) gave a loss above 0.1 in 11 of 12 replays from the regenerated step-150 state, and
the step-195 batch in 6. The replay logs only hold the batch mean, so this script

  batches  rebuilds the batches of logged steps 151 to 250 exactly as train_lib does (logged
           step s uses train_batch(cfg, s - 1)) and computes descriptors of each example
  forward  loads the regenerated step-150 state and runs `forward` (no update) on each of the
           100 batches, in the harness's composition and order. One file per step, so a
           relaunch skips finished steps. Checks the step-151 mean against 0.01066469366196543.
           Then two order and composition checks on batch 185 (reversed order, and its top
           examples forwarded inside the step-151 batch) to see whether a per-example loss
           depends on its batch-mates.
  topk     saves the same weights for sampling and reads the top-20 next-token log-probs at the
           answer position for the highest-loss examples, to see which letter the model prefers.
  analyze  tables.json and one figure

Every call uses the free-tier model ID. One ServiceClient, closed at the end. No adapter export.
Outputs: artifacts/batch185/
"""
import json, math, random, statistics, sys, time
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import train_lib as tl  # noqa: E402
import task_pointer as tp  # noqa: E402

MODEL_ID = "thinkingmachines/Inkling-2-Mini:peft:65536:free"
assert tl.MODEL_ID == MODEL_ID, "free tier only (D-001)"
assert tp.MODEL_ID == MODEL_ID, "free tier only (D-001)"
REGEN = "tinker://138b7104-a35d-5c26-8ee2-b89d87c4b041:train:0/weights/det_regen_s150-s150"
OUT = Path("artifacts/batch185")
FWD = OUT / "forward"
REPLAY = Path("artifacts/e2_collapse2")
FIRST, LAST = 151, 250
LOSS_151 = 0.01066469366196543
N_TOPK = 64  # examples read with the sampler, highest loss first (batches 185 and 195 always included)


def cfg():
    return tl.Config(name="batch185", out_dir=OUT / "unused", optimizer="adamw", lr=2.9, rank=8,
                     lora_seed=0, data_seed=1, train_conds=["k4"], batch=32, steps=LAST,
                     eval_conds=["k4"], adam_eps=1e4)


def batch(step):
    """Examples of logged step `step` (the harness logs step + 1 for loop index step)."""
    return tl.train_batch(cfg(), step - 1)


# ---------------------------------------------------------------- descriptors

def describe(e):
    f = e.tables["A"]
    p = e.path
    order = [ln.split(" -> ")[0] for ln in e.prompt.split("\n") if " -> " in ln]
    assert len(order) == 26 and sorted(order) == list(tp.LETTERS)
    line = {x: i for i, x in enumerate(order)}
    hop_lines = [line[x] for x in p[:-1]]          # line read at each of the 4 hops
    gaps = [b - a for a, b in zip(hop_lines, hop_lines[1:])]
    # cycle of the permutation through the start letter
    c, x = 1, f[p[0]]
    while x != p[0]:
        x, c = f[x], c + 1
    ids, w = tp.sft_tokens(e)
    alpha = [ord(b) - ord(a) for a, b in zip(p, p[1:])]
    return {
        "start": p[0], "answer": p[-1], "path": "".join(p),
        "n_tokens": len(ids),
        "cycle_len": c,                              # >= 5 since the path has 5 distinct letters
        "f_answer_is_start": f[p[-1]] == p[0],       # cycle of length 5
        "f5": f[p[-1]],                              # one hop too many
        "n_fixed_points": sum(f[y] == y for y in tp.LETTERS),
        "hop_lines": hop_lines,
        "answer_line": line[p[-1]],                  # line where the answer appears as a key
        "answer_image_line": line[p[-2]],            # line where the answer appears as an image
        "start_line": line[p[0]],
        "min_hop_line": min(hop_lines), "max_hop_line": max(hop_lines),
        "mean_hop_line": sum(hop_lines) / 4,
        "n_backward_hops": sum(g < 0 for g in gaps),  # next lookup line is above the current one
        "n_adjacent_hops": sum(abs(g) == 1 for g in gaps),
        "mean_abs_gap": sum(abs(g) for g in gaps) / 3,
        "n_alpha_neighbour_hops": sum(abs(a) == 1 for a in alpha),  # e.g. c -> d
        "start_is_answer_neighbour": abs(ord(p[0]) - ord(p[-1])) == 1,
    }


def build_batches():
    f = OUT / "batches.json"
    if f.exists():
        return json.loads(f.read_text())
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for s in range(FIRST, LAST + 1):
        for i, e in enumerate(batch(s)):
            rows.append({"step": s, "idx": i, **describe(e)})
    f.write_text(json.dumps(rows))
    print(f"[batches] {len(rows)} examples", flush=True)
    return rows


# ---------------------------------------------------------------- Tinker

class Session:
    def __init__(self):
        OUT.mkdir(parents=True, exist_ok=True)
        self.log = tl.RunLog(OUT, append=True)

    def __enter__(self):
        import tinker
        self.sc = tinker.ServiceClient()
        return self

    def __exit__(self, et, ev, tb):
        status, detail = ("success", "batch185 forward probe") if et is None else ("errored", f"{et.__name__}: {ev}"[:500])
        try:
            self.sc.close(status, detail=detail).result()
        except Exception as e:  # noqa: BLE001
            self.log.error("close", e, 0, False)
        self.log.close()
        return False

    def call(self, fn, what):
        return tl.retry(self.log, lambda: fn().result(timeout=tl.STEP_TIMEOUT), what)


def fwd_losses(S, tc, exs, what):
    datums = [tp.to_datum(e) for e in exs]
    fb = S.call(lambda: tc.forward(datums, "cross_entropy"), what)
    return [-x for x in tl._answer_logps(fb, datums)], fb.metrics


def forward_and_topk():
    from tinker import types
    FWD.mkdir(parents=True, exist_ok=True)
    todo = [s for s in range(FIRST, LAST + 1) if not (FWD / f"step{s}.json").exists()]
    checks_f, topk_f = OUT / "order_checks.json", OUT / "topk.json"
    if not todo and checks_f.exists() and topk_f.exists():
        print("[forward] done", flush=True)
        return
    with Session() as S:
        t0 = time.time()
        tc = tl.retry(S.log, lambda: S.sc.create_training_client_from_state_with_optimizer(
            REGEN, base_model=MODEL_ID, user_metadata={"purpose": "batch185"}).result(), "create_from_state")
        print(f"[forward] client {time.time()-t0:.0f}s, {len(todo)} steps to do", flush=True)
        for s in todo:
            loss, m = fwd_losses(S, tc, batch(s), f"fwd{s}")
            (FWD / f"step{s}.json").write_text(json.dumps({"step": s, "loss": loss, "metrics": m}))
            if s == FIRST:
                mean = sum(loss) / len(loss)
                print(f"[forward] step {s} mean {mean!r} (expected {LOSS_151!r})", flush=True)
                assert mean == LOSS_151, "batch or state differs from note 17"
            if s % 10 == 0:
                print(f"[forward] step {s} mean {sum(loss)/len(loss):.4f} {time.time()-t0:.0f}s", flush=True)

        if not checks_f.exists():
            # Does a per-example loss depend on its batch-mates? Same weights, same examples,
            # (a) batch 185 in reversed order, (b) the 4 highest-loss examples of batch 185 placed
            # in the step-151 batch in place of its first 4, (c) batch 185 alone at batch size 8.
            b185 = batch(185)
            base = json.loads((FWD / "step185.json").read_text())["loss"]
            top4 = sorted(range(32), key=lambda i: -base[i])[:4]
            rev, _ = fwd_losses(S, tc, b185[::-1], "rev185")
            mixed_exs = [b185[i] for i in top4] + batch(151)[4:]
            mixed, _ = fwd_losses(S, tc, mixed_exs, "mix185")
            small, _ = fwd_losses(S, tc, b185[:8], "small185")
            checks_f.write_text(json.dumps({
                "base_185": base, "reversed_185": rev[::-1], "top4_idx": top4,
                "top4_in_batch151": mixed[:4], "first8_alone": small}))
            print("[forward] order checks written", flush=True)

        if not topk_f.exists():
            rows = []
            for s in range(FIRST, LAST + 1):
                for i, x in enumerate(json.loads((FWD / f"step{s}.json").read_text())["loss"]):
                    rows.append((x, s, i))
            pick = {(s, i) for _, s, i in rows if s in (185, 195)}
            for _, s, i in sorted(rows, reverse=True):
                if len(pick) >= N_TOPK + 32:
                    break
                pick.add((s, i))
            samp = tl.retry(S.log, lambda: tc.save_weights_and_get_sampling_client().result(), "sampler")
            cache, out = {}, []
            for s, i in sorted(pick):
                exs = cache.setdefault(s, batch(s))
                e = exs[i]
                ids = tp.prompt_tokens(e, prefill=True) + [tp.LETTER_TOKENS[e.answer]]
                r = tl.retry(S.log, lambda: samp.sample(
                    types.ModelInput.from_ints(ids), 1, types.SamplingParams(max_tokens=1, temperature=0.0),
                    include_prompt_logprobs=True, topk_prompt_logprobs=20,
                    prompt_logprobs_last_n=1).result(), f"topk {s}/{i}")
                top = [(tp.TOK.decode([int(t)]).strip(), float(lp)) for t, lp in r.topk_prompt_logprobs[-1]]
                out.append({"step": s, "idx": i, "lp_answer": float(r.prompt_logprobs[-1]), "top": top})
            topk_f.write_text(json.dumps(out))
            print(f"[topk] {len(out)} examples", flush=True)


# ---------------------------------------------------------------- analysis

def load_all():
    rows = build_batches()
    for r in rows:
        r["loss"] = json.loads((FWD / f"step{r['step']}.json").read_text())["loss"][r["idx"]]
    return rows


def replay_losses():
    t = json.loads((REPLAY / "tables.json").read_text())
    out = {}
    for run, v in t["runs"].items():
        out[run] = v["losses"]
    return out, t["runs_above_0.1_by_step"]


def spearman(x, y):
    def rank(v):
        o = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        i = 0
        while i < len(o):
            j = i
            while j + 1 < len(o) and v[o[j + 1]] == v[o[i]]:
                j += 1
            for k in range(i, j + 1):
                r[o[k]] = (i + j) / 2
            i = j + 1
        return r
    rx, ry = rank(x), rank(y)
    mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = math.sqrt(sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry))
    return num / den if den else float("nan")


def perm_p(x, y, n=2000, seed=0):
    """Two-sided permutation p-value of the Spearman correlation."""
    rng = random.Random(seed)
    r0 = abs(spearman(x, y))
    yy, hit = list(y), 0
    for _ in range(n):
        rng.shuffle(yy)
        hit += abs(spearman(x, yy)) >= r0
    return (hit + 1) / (n + 1)


NUM = ["cycle_len", "n_fixed_points", "answer_line", "answer_image_line", "start_line", "min_hop_line",
       "max_hop_line", "mean_hop_line", "n_backward_hops", "n_adjacent_hops", "mean_abs_gap",
       "n_alpha_neighbour_hops", "f_answer_is_start", "start_is_answer_neighbour"]


def analyze():
    rows = load_all()
    checks = json.loads((OUT / "order_checks.json").read_text())
    topk = json.loads((OUT / "topk.json").read_text())
    rl, above = replay_losses()
    by_step = {}
    for r in rows:
        by_step.setdefault(r["step"], []).append(r)
    T = {"n_examples": len(rows), "state": REGEN}
    T["n_tokens_distinct"] = sorted({r["n_tokens"] for r in rows})
    means = {s: sum(r["loss"] for r in v) / len(v) for s, v in by_step.items()}
    T["step151_mean"] = means[151]
    T["step151_matches_note17"] = means[151] == LOSS_151
    rank_mean = sorted(means, key=lambda s: -means[s])
    T["batch_mean_at_s150"] = {str(s): means[s] for s in range(FIRST, LAST + 1)}
    T["batch_mean_rank_top10"] = [[s, means[s]] for s in rank_mean[:10]]
    T["batch_mean_median"] = statistics.median(means.values())
    # replay: mean over the 12 runs of each step's loss
    runs = sorted(rl)
    rep_mean = {s: statistics.mean(rl[r][str(s)] for r in runs) for s in range(FIRST, LAST + 1)}
    T["replay_runs"] = runs
    T["replay_loss_185"] = {r: rl[r]["185"] for r in runs}
    T["replay_loss_195"] = {r: rl[r]["195"] for r in runs}
    T["corr_s150_mean_vs_replay_mean"] = {"spearman": spearman([means[s] for s in means], [rep_mean[s] for s in means]),
                                          "perm_p": perm_p([means[s] for s in means], [rep_mean[s] for s in means])}
    cnt = {int(k): v for k, v in above.items()}
    T["corr_s150_mean_vs_replay_spike_count"] = {
        "spearman": spearman([means[s] for s in means], [cnt.get(s, 0) for s in means]),
        "perm_p": perm_p([means[s] for s in means], [cnt.get(s, 0) for s in means])}
    T["rank_of_185_by_s150_mean"] = rank_mean.index(185) + 1
    T["rank_of_195_by_s150_mean"] = rank_mean.index(195) + 1

    # concentration inside batches 185 and 195
    allloss = sorted((r["loss"] for r in rows), reverse=True)
    q99, q95 = allloss[int(0.01 * len(allloss)) - 1], allloss[int(0.05 * len(allloss)) - 1]
    T["loss_quantiles_all"] = {"median": statistics.median(allloss), "q95": q95, "q99": q99,
                               "max": allloss[0]}
    for s in (185, 195, 151):
        v = sorted(by_step[s], key=lambda r: -r["loss"])
        tot = sum(r["loss"] for r in v)
        T[f"batch{s}"] = {
            "mean": tot / 32, "median": statistics.median(r["loss"] for r in v),
            "share_top1": v[0]["loss"] / tot, "share_top3": sum(r["loss"] for r in v[:3]) / tot,
            "mean_without_top1": (tot - v[0]["loss"]) / 31,
            "mean_without_top3": (tot - sum(r["loss"] for r in v[:3])) / 29,
            "n_above_q99_all": sum(r["loss"] >= q99 for r in v),
            "n_above_q95_all": sum(r["loss"] >= q95 for r in v),
            "top5": [{k: r[k] for k in ("idx", "loss", "path", "cycle_len", "f5", "hop_lines", "answer_line",
                                        "n_backward_hops", "n_adjacent_hops", "n_fixed_points")} for r in v[:5]],
        }
    # how many batches have one example carrying > half the batch loss
    T["n_batches_top1_share_above_0.5"] = sum(
        max(r["loss"] for r in v) / sum(r["loss"] for r in v) > 0.5 for v in by_step.values())
    tot_all = sum(r["loss"] for r in rows)
    T["share_of_total_loss_top1pct"] = sum(r["loss"] for r in rows if r["loss"] >= q99) / tot_all
    T["share_of_total_loss_top_example"] = allloss[0] / tot_all
    T["n_examples_loss_above_ln2"] = sum(r["loss"] > math.log(2) for r in rows)
    T["n_batches_with_example_above_ln2"] = sum(any(r["loss"] > math.log(2) for r in v) for v in by_step.values())
    m185_wo = T["batch185"]["mean_without_top1"]
    T["rank_of_185_mean_without_top1"] = 1 + sum(means[s] > m185_wo for s in means if s != 185)

    # batch-mate dependence
    b = checks["base_185"]
    T["order_checks"] = {
        "reversed_max_abs_diff": max(abs(x - y) for x, y in zip(b, checks["reversed_185"])),
        "reversed_bit_equal": sum(x == y for x, y in zip(b, checks["reversed_185"])),
        "top4_idx": checks["top4_idx"],
        "top4_in_185": [b[i] for i in checks["top4_idx"]],
        "top4_in_batch151": checks["top4_in_batch151"],
        "first8_alone_max_abs_diff": max(abs(x - y) for x, y in zip(b[:8], checks["first8_alone"])),
        "first8_alone_bit_equal": sum(x == y for x, y in zip(b[:8], checks["first8_alone"])),
    }

    # descriptors: Spearman with per-example loss, and mean in the top 1% against the rest
    losses = [r["loss"] for r in rows]
    top = [r for r in rows if r["loss"] >= q99]
    rest = [r for r in rows if r["loss"] < q99]
    D = {}
    for k in NUM:
        x = [float(r[k]) for r in rows]
        D[k] = {"spearman": spearman(x, losses), "perm_p": perm_p(x, losses, n=1000),
                "mean_top1pct": statistics.mean(float(r[k]) for r in top),
                "mean_rest": statistics.mean(float(r[k]) for r in rest)}
    T["descriptors"] = D
    T["n_top1pct"] = len(top)
    # answer and start letters among the top 1%
    T["top1pct_answers"] = sorted(r["answer"] for r in top)
    T["top1pct_starts"] = sorted(r["start"] for r in top)
    from collections import Counter
    ans_mean = {L: statistics.mean(r["loss"] for r in rows if r["answer"] == L) for L in tp.LETTERS}
    T["mean_loss_by_answer"] = dict(sorted(ans_mean.items(), key=lambda kv: -kv[1]))
    T["n_by_answer"] = dict(Counter(r["answer"] for r in rows))

    # what the model prefers on the high-loss examples (sampler top-20 at the answer position)
    look = {(r["step"], r["idx"]): r for r in rows}
    tk = []
    for t in topk:
        r = look[(t["step"], t["idx"])]
        p = r["path"]
        best = t["top"][0][0]
        role = ("answer" if best == p[4] else f"path[{p.index(best)}]" if best in p else
                "f5" if best == r["f5"] else "other")
        second = next((L for L, _ in t["top"] if L != p[4]), None)
        role2 = (f"path[{p.index(second)}]" if second in p else "f5" if second == r["f5"] else "other")
        tk.append({"step": t["step"], "idx": t["idx"], "loss_forward": r["loss"], "loss_sampler": -t["lp_answer"],
                   "greedy": best, "greedy_role": role, "top_wrong": second, "top_wrong_role": role2,
                   "top_wrong_lp": next(lp for L, lp in t["top"] if L == second) if second else None,
                   "path": p, "f5": r["f5"]})
    T["topk"] = tk
    hi = [x for x in tk if x["loss_forward"] >= q99]
    T["topk_top1pct_wrong_roles"] = dict(Counter(x["top_wrong_role"] for x in hi))
    T["topk_top1pct_greedy_roles"] = dict(Counter(x["greedy_role"] for x in hi))
    T["topk_all_wrong_roles"] = dict(Counter(x["top_wrong_role"] for x in tk))
    T["sampler_vs_forward_max_abs_diff"] = max(abs(x["loss_forward"] - x["loss_sampler"]) for x in tk)
    (OUT / "tables.json").write_text(json.dumps(T, indent=1))
    print(json.dumps({k: T[k] for k in ("step151_mean", "step151_matches_note17", "batch_mean_rank_top10",
                                         "rank_of_185_by_s150_mean", "rank_of_195_by_s150_mean",
                                         "loss_quantiles_all", "batch185", "batch195", "order_checks",
                                         "corr_s150_mean_vs_replay_mean", "corr_s150_mean_vs_replay_spike_count",
                                         "topk_top1pct_wrong_roles", "topk_top1pct_greedy_roles",
                                         "topk_all_wrong_roles", "sampler_vs_forward_max_abs_diff")}, indent=1))
    print(json.dumps(D, indent=1))
    plot(rows, means, rep_mean)


def plot(rows, means, rep_mean):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mlstyle import figsize
    from mlstyle import mpl as ms
    ms.use("blog")
    c = ms.color_map(["Other batches", "Batches 185 and 195"])
    fig, ax = plt.subplots(figsize=figsize("blog"))
    for name, keep in (("Other batches", lambda s: s not in (185, 195)),
                       ("Batches 185 and 195", lambda s: s in (185, 195))):
        sel = [r for r in rows if keep(r["step"])]
        ms.dots(ax, [r["step"] for r in sel], [r["loss"] for r in sel], c[name])
    ax.set_yscale("log")
    ax.set_xlabel("Training step of the batch")
    ms.titles(ax, "Per-example answer loss at the step-150 weights",
              ylabel="Answer loss (nats)", key=c)
    ms.save(fig, str(OUT / "per_example_loss"))


if __name__ == "__main__":
    what = sys.argv[1:] or ["batches", "forward", "analyze"]
    if "batches" in what:
        build_batches()
    if "forward" in what:
        forward_and_topk()
    if "analyze" in what:
        analyze()

"""Where does the training path become nondeterministic?

Note 14 found that replays from one saved state agree on the first loss and differ from the
second step on. Note 16 found the sampler bit-deterministic. This script tests the training
client directly on one saved state of the sgd_k4_s0_long settings.

The step-150 state of sgd_k4_s0_long had a 24 h TTL and had expired when this script was
written (the server returns 404 for its path and lists no checkpoints). `regen` therefore
retrains the same configuration (scripts/15 settings: k4 only, AdamW eps 1e4, lr 2.9, beta1 0.9,
beta2 0.95, wd 0, rank 8, LoRA seed 0, data seed 1, batch 32) for 150 steps and saves a new
step-150 state with a 30-day TTL. Because training is not deterministic, this is a new state,
not the old one.

Batch 1 is the step-151 batch (train_batch(cfg, 150)) and batch 2 the step-152 batch
(train_batch(cfg, 151)), both of data seed 1.

  regen   train steps 0 to 150, eval k1/k4/reverse at 150, save state, export final adapter stats
  p12     one client from the state: forward x8 on batch 1 (test 1), forward_backward x8 on
          batch 1 with no optim_step (test 2), then one optim_step and forward on batch 2
          (accumulation check, compared against p3)
  p3      R=4 fresh reloads, each: forward batch 2, forward_backward batch 1, optim_step
          (SGD mode as in the original), forward batch 2 (test 3)
  p4      two fresh rank-8 LoRA clients (seed 0), forward_backward batch 1, one AdamW step with
          lr = eps = 1e3, export, compare the two B tensors entrywise (test 4)
  analyze tables.json

Every call uses the free-tier model ID. One ServiceClient at a time, each closed.
Outputs: artifacts/train_determinism/
"""
import json, math, shutil, sys, tempfile, time
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import train_lib as tl  # noqa: E402
import task_pointer as tp  # noqa: E402
import tinker  # noqa: E402
from tinker import types  # noqa: E402

MODEL_ID = "thinkingmachines/Inkling-2-Mini:peft:65536:free"
assert tl.MODEL_ID == MODEL_ID, "free tier only (D-001)"
OUT = Path("artifacts/train_determinism")
REGEN = OUT / "regen_s150"
ORIG = Path("artifacts/e2_single/sgd_k4_s0_long")
R_REPEAT, R_RELOAD = 8, 4
F32_EPS, BF16_EPS = 2.0 ** -23, 2.0 ** -7


def base_cfg(**kw):
    c = json.loads((ORIG / "config.json").read_text())
    c.update(name="det_regen_s150", out_dir=REGEN, steps=150, eval_steps=[150],
             eval_conds=["k1", "k4", "reverse"], export_steps=[], export_step0=False,
             state_ttl=30 * 86400)
    c.update(kw)
    return tl.Config(**c)


def state_path():
    recs = [json.loads(l) for l in (REGEN / "train_log.jsonl").read_text().splitlines() if l.strip()]
    st = [r for r in recs if r["type"] == "state" and r["step"] == 150]
    assert len(st) == 1, st
    return st[0]["path"]


def batches():
    cfg = base_cfg()
    b1 = [tp.to_datum(e) for e in tl.train_batch(cfg, 150)]
    b2 = [tp.to_datum(e) for e in tl.train_batch(cfg, 151)]
    return b1, b2


def sgd_params():
    return tl._optim_params(base_cfg())


def out_rec(fb, datums):
    """Per-example answer loss, the full per-token logprob arrays, output keys and metrics."""
    lps = tl._answer_logps(fb, datums)
    return {"loss": [-x for x in lps],
            "logprobs": [tl._tolist(o["logprobs"]) for o in fb.loss_fn_outputs],
            "keys": sorted(fb.loss_fn_outputs[0].keys()), "output_type": fb.loss_fn_output_type,
            "metrics": fb.metrics}


class Session:
    """One ServiceClient, closed on exit; RunLog for retry bookkeeping."""

    def __init__(self, d: Path):
        d.mkdir(parents=True, exist_ok=True)
        self.log = tl.RunLog(d, append=True)
        self.status, self.detail = "errored", ""

    def __enter__(self):
        self.sc, self.rest = tinker.ServiceClient(), tinker.RestClient()
        return self

    def __exit__(self, et, ev, tb):
        if et is None:
            self.status, self.detail = "success", "train determinism probe"
        else:
            self.detail = f"{et.__name__}: {ev}"[:500]
        try:
            self.sc.close(self.status, detail=self.detail).result()
        except Exception as e:  # noqa: BLE001
            self.log.error("close", e, 0, False)
        self.log.close()
        return False

    def from_state(self):
        return tl.retry(self.log, lambda: self.sc.create_training_client_from_state_with_optimizer(
            state_path(), base_model=MODEL_ID, user_metadata={"purpose": "det"}).result(), "create_from_state")

    def call(self, fut_fn, what):
        return tl.retry(self.log, lambda: fut_fn().result(timeout=tl.STEP_TIMEOUT), what)


def regen():
    if (REGEN / "adapter_stats.json").exists():
        print("[regen] done", flush=True)
        return
    s = tl.run(base_cfg(), resume=False)
    print("[regen]", json.dumps(s["timing"]), flush=True)
    rest = tinker.RestClient()
    print("[regen] state", state_path(), rest.get_weights_info_by_tinker_path(state_path()).result(), flush=True)


def p12():
    d = OUT / "p12"
    if (d / "result.json").exists():
        return
    b1, b2 = batches()
    res = {"forward": [], "forward_backward": []}
    with Session(d) as S:
        t0 = time.time()
        tc = S.from_state()
        res["client_seconds"] = round(time.time() - t0, 1)
        for i in range(R_REPEAT):
            res["forward"].append(out_rec(S.call(lambda: tc.forward(b1, "cross_entropy"), f"fwd{i}"), b1))
            print(f"[p12] forward {i} loss_mean {sum(res['forward'][-1]['loss'])/32:.17g}", flush=True)
        for i in range(R_REPEAT):
            res["forward_backward"].append(out_rec(S.call(lambda: tc.forward_backward(b1, "cross_entropy"), f"fb{i}"), b1))
            print(f"[p12] fb {i} loss_mean {sum(res['forward_backward'][-1]['loss'])/32:.17g}", flush=True)
        op = S.call(lambda: tc.optim_step(sgd_params()), "optim")
        res["optim_metrics"] = getattr(op, "metrics", None)
        res["after_8fb_step_forward_b2"] = out_rec(S.call(lambda: tc.forward(b2, "cross_entropy"), "fwd_b2"), b2)
        print(f"[p12] after 8 fb + step, batch-2 loss {sum(res['after_8fb_step_forward_b2']['loss'])/32:.17g}", flush=True)
    (d / "result.json").write_text(json.dumps(res))


def p3():
    d = OUT / "p3"
    b1, b2 = batches()
    for r in range(R_RELOAD):
        f = d / f"reload{r}.json"
        if f.exists():
            continue
        res = {}
        with Session(d) as S:
            tc = S.from_state()
            res["b2_before"] = out_rec(S.call(lambda: tc.forward(b2, "cross_entropy"), "fwd_b2_pre"), b2)
            res["fb_b1"] = out_rec(S.call(lambda: tc.forward_backward(b1, "cross_entropy"), "fb_b1"), b1)
            op = S.call(lambda: tc.optim_step(sgd_params()), "optim")
            res["optim_metrics"] = getattr(op, "metrics", None)
            res["b2_after"] = out_rec(S.call(lambda: tc.forward(b2, "cross_entropy"), "fwd_b2_post"), b2)
        print(f"[p3] reload {r}: b1 {sum(res['fb_b1']['loss'])/32:.17g} b2 pre "
              f"{sum(res['b2_before']['loss'])/32:.17g} post {sum(res['b2_after']['loss'])/32:.17g}", flush=True)
        f.write_text(json.dumps(res))


P4_LR = P4_EPS = 1e3


def p4():
    """Two fresh rank-8 seed-0 clients, one large-eps AdamW step on batch 1, compare exported B."""
    import torch
    from safetensors import safe_open
    d = OUT / "p4"
    d.mkdir(parents=True, exist_ok=True)
    if (d / "result.json").exists():
        return
    b1, _ = batches()
    tmp = Path(tempfile.mkdtemp(prefix="det4_"))
    files, meta = [], []
    try:
        for i in range(2):
            with Session(d) as S:
                tc = tl.retry(S.log, lambda: S.sc.create_lora_training_client(
                    base_model=MODEL_ID, rank=8, seed=0, optimizer=types.AdamOptimizerConfig(),
                    user_metadata={"purpose": "det"}).result(), "create")
                fb = S.call(lambda: tc.forward_backward(b1, "cross_entropy"), "fb")
                op = S.call(lambda: tc.optim_step(types.AdamParams(learning_rate=P4_LR, eps=P4_EPS)), "optim")
                exp = tl.retry(S.log, lambda: tc.save_weights_external(f"det4-{i}", ttl_seconds=3600).result(), "export")
                sub = tmp / f"c{i}"
                sub.mkdir()
                st, conf = tl.download_adapter(S.log, S.rest, exp.path, sub)
                files.append(st)
                meta.append({"loss": [-x for x in tl._answer_logps(fb, b1)], "metrics": fb.metrics,
                             "optim_metrics": getattr(op, "metrics", None), "conf": conf,
                             "file_bytes": st.stat().st_size})
            print(f"[p4] client {i} done, loss_mean {sum(meta[-1]['loss'])/32:.17g}", flush=True)
        rows, hist = [], {"loop": [], "other": []}
        qs = [0.5, 0.9, 0.99, 0.999]
        with safe_open(str(files[0]), "pt") as f0, safe_open(str(files[1]), "pt") as f1:
            keys = sorted(f0.keys())
            assert keys == sorted(f1.keys())
            dtypes = sorted({str(f0.get_slice(k).get_dtype()) for k in keys})
            gen = torch.Generator().manual_seed(0)
            for k in keys:
                m = tl.KEY_RE.match(k)
                layer = int(m[1]) if m and m[1] is not None else None
                mod, ab = (m[2], m[3]) if m else (k, "?")
                x, y = f0.get_tensor(k).double(), f1.get_tensor(k).double()
                row = {"key": k, "layer": layer, "module": mod, "AB": ab, "n": x.numel(),
                       "n_equal": int((x == y).sum()), "n_nonzero": int(((x != 0) | (y != 0)).sum()),
                       "fro": x.norm().item(), "diff_fro": (x - y).norm().item()}
                if ab == "B":
                    nz = (x != 0) | (y != 0)
                    rel = ((x - y).abs()[nz] / torch.maximum(x.abs(), y.abs())[nz])
                    # gradient via the exact inverse of the first Adam step: |g| = eps u / (1 - u), u = |dB| / lr
                    gx = P4_EPS * (x.abs() / P4_LR) / (1 - x.abs() / P4_LR) * torch.sign(-x)
                    gy = P4_EPS * (y.abs() / P4_LR) / (1 - y.abs() / P4_LR) * torch.sign(-y)
                    row.update(g_fro=gx.norm().item(), g_diff_fro=(gx - gy).norm().item(),
                               u_max=max(x.abs().max().item(), y.abs().max().item()) / P4_LR,
                               sign_flips=int((torch.sign(x) * torch.sign(y) < 0).sum()))
                    if rel.numel():
                        row["rel_q"] = {str(q): torch.quantile(rel[torch.randperm(rel.numel(), generator=gen)[:1_000_000]], q).item() for q in qs}
                        row["rel_max"] = rel.max().item()
                        sel = rel[torch.randperm(rel.numel(), generator=gen)[:200_000]]
                        hist["loop" if layer is not None and layer in tl.LOOP else "other"].append(sel.float())
                rows.append(row)
        pooled = {}
        for g, v in hist.items():
            if v:
                t = torch.cat(v)
                pooled[g] = {"n_sampled": t.numel(), "frac_zero": (t == 0).float().mean().item(),
                             **{f"q{q}": torch.quantile(t[:2_000_000].double(), q).item() for q in qs}}
        res = {"meta": meta, "dtypes": dtypes, "rows": rows, "pooled_rel": pooled}
        (d / "result.json").write_text(json.dumps(res))
        # keep a histogram-ready sample for plotting (small)
        import numpy as np
        np.savez_compressed(d / "rel_sample.npz", **{g: torch.cat(v)[:400_000].numpy() for g, v in hist.items() if v})
    finally:
        shutil.rmtree(tmp, ignore_errors=True)  # both 371 MB adapters deleted


def _cmp(recs, ref=None):
    """Compare a list of out_rec dicts with the first one (or ref): bit identity and relative size."""
    ref = ref or recs[0]
    out = {"n": len(recs), "all_loss_bit_identical": True, "all_logprobs_bit_identical": True,
           "metrics_identical": True, "per_rep": []}
    for r in recs:
        dl = [abs(a - b) / abs(b) if b else (0.0 if a == b else math.inf) for a, b in zip(r["loss"], ref["loss"])]
        lp_rel, n_diff = 0.0, 0
        for la, lb in zip(r["logprobs"], ref["logprobs"]):
            for a, b in zip(la, lb):
                if a != b:
                    n_diff += 1
                    lp_rel = max(lp_rel, abs(a - b) / max(abs(b), 1e-30))
        mean_a, mean_b = sum(r["loss"]) / len(r["loss"]), sum(ref["loss"]) / len(ref["loss"])
        same_m = {k: r["metrics"].get(k) == ref["metrics"].get(k) for k in ref["metrics"]}
        out["per_rep"].append({"loss_mean": mean_a, "loss_mean_rel_diff": abs(mean_a - mean_b) / abs(mean_b),
                               "max_rel_diff_example_loss": max(dl), "median_rel_diff_example_loss": sorted(dl)[len(dl) // 2],
                               "n_examples_loss_differ": sum(a != b for a, b in zip(r["loss"], ref["loss"])),
                               "n_logprob_entries_differ": n_diff, "max_rel_diff_logprob_entry": lp_rel,
                               "metrics_differ": [k for k, v in same_m.items() if not v],
                               "metrics": r["metrics"]})
        out["all_loss_bit_identical"] &= r["loss"] == ref["loss"]
        out["all_logprobs_bit_identical"] &= n_diff == 0
        out["metrics_identical"] &= all(same_m.values())
    out["n_logprob_entries"] = sum(len(x) for x in ref["logprobs"])
    return out


def analyze():
    res = {"f32_eps": F32_EPS, "bf16_eps": BF16_EPS}
    rl = [json.loads(l) for l in (REGEN / "train_log.jsonl").read_text().splitlines() if l.strip()]
    orig = [json.loads(l) for l in (ORIG / "train_log.jsonl").read_text().splitlines() if l.strip()]
    ost = json.loads((ORIG / "adapter_stats_step150.json").read_text())
    nst = json.loads((REGEN / "adapter_stats.json").read_text())
    tl_ = lambda recs: {r["step"]: r["loss_mean"] for r in recs if r["type"] == "train"}  # noqa: E731
    lr_, lo = tl_(rl), tl_(orig)
    ev = lambda recs: [r["summary"] for r in recs if r["type"] == "eval" and r["step"] == 150][0]  # noqa: E731
    res["regen"] = {
        "state_path": state_path(),
        "eval150": {c: v["acc"] for c, v in ev(rl).items()},
        "eval150_original": {c: v["acc"] for c, v in ev(orig).items() if c in ("k1", "k4", "reverse")},
        "B_norm_150": math.sqrt(sum(x["B_fro"] ** 2 for x in nst["rows"])),
        "B_norm_150_original": math.sqrt(sum(x["B_fro"] ** 2 for x in ost["rows"])),
        "loss_step1": (lr_[1], lo[1]),
        "loss_step2": (lr_[2], lo[2]),
        "loss_mean_141_150": (sum(lr_[s] for s in range(141, 151)) / 10, sum(lo[s] for s in range(141, 151)) / 10),
        "n_steps_above_0.1_101_150": (sum(lr_[s] > 0.1 for s in range(101, 151)), sum(lo[s] > 0.1 for s in range(101, 151))),
        "max_loss_101_150": (max(lr_[s] for s in range(101, 151)), max(lo[s] for s in range(101, 151))),
    }
    p = OUT / "p12" / "result.json"
    if p.exists():
        r = json.loads(p.read_text())
        res["test1_forward_x8"] = _cmp(r["forward"])
        res["test2_fb_x8"] = _cmp(r["forward_backward"])
        res["fb_vs_forward"] = _cmp([r["forward_backward"][0]], ref=r["forward"][0])
        res["output_keys"] = {"forward": r["forward"][0]["keys"], "fb": r["forward_backward"][0]["keys"],
                              "type": r["forward"][0]["output_type"],
                              "forward_metrics_keys": sorted(r["forward"][0]["metrics"]),
                              "optim_metrics": r["optim_metrics"]}
        res["after_8fb_b2_loss_mean"] = sum(r["after_8fb_step_forward_b2"]["loss"]) / 32
    rel = sorted((OUT / "p3").glob("reload*.json"))
    if rel:
        R = [json.loads(f.read_text()) for f in rel]
        res["test3"] = {"b2_before": _cmp([x["b2_before"] for x in R]), "fb_b1": _cmp([x["fb_b1"] for x in R]),
                        "b2_after": _cmp([x["b2_after"] for x in R]),
                        "optim_metrics": [x["optim_metrics"] for x in R]}
        if p.exists():
            res["test3"]["fb_b1_vs_p12_forward"] = _cmp([R[0]["fb_b1"]], ref=r["forward"][0])
            res["accumulation_check"] = {
                "b2_after_8fb_then_step": res["after_8fb_b2_loss_mean"],
                "b2_after_1fb_then_step": [sum(x["b2_after"]["loss"]) / 32 for x in R],
                "b2_before_step": sum(R[0]["b2_before"]["loss"]) / 32}
        a = [sum(x["b2_after"]["loss"]) / 32 for x in R]
        b = sum(R[0]["b2_before"]["loss"]) / 32
        res["test3"]["b2_after_spread_over_change"] = (max(a) - min(a)) / abs(sum(a) / len(a) - b)
    p = OUT / "p4" / "result.json"
    if p.exists():
        q = json.loads(p.read_text())
        rows = q["rows"]
        def agg(sel):
            rs = [x for x in rows if sel(x)]
            return {"n_tensors": len(rs), "n_entries": sum(x["n"] for x in rs),
                    "frac_entries_equal": sum(x["n_equal"] for x in rs) / sum(x["n"] for x in rs),
                    "rel_fro_diff": math.sqrt(sum(x["diff_fro"] ** 2 for x in rs)) / math.sqrt(sum(x["fro"] ** 2 for x in rs)),
                    **({"rel_fro_diff_g": math.sqrt(sum(x["g_diff_fro"] ** 2 for x in rs)) / math.sqrt(sum(x["g_fro"] ** 2 for x in rs)),
                        "u_max": max(x["u_max"] for x in rs), "sign_flips": sum(x["sign_flips"] for x in rs),
                        "per_tensor_rel_fro_diff_range": (min(x["diff_fro"] / x["fro"] for x in rs if x["fro"] > 0),
                                                          max(x["diff_fro"] / x["fro"] for x in rs if x["fro"] > 0))}
                       if rs and "g_fro" in rs[0] else {})}
        isB = lambda x: x["AB"] == "B"  # noqa: E731
        loop = lambda x: x["layer"] is not None and x["layer"] in tl.LOOP  # noqa: E731
        res["test4"] = {
            "dtypes": q["dtypes"], "loss_identical": q["meta"][0]["loss"] == q["meta"][1]["loss"],
            "loss_max_rel_diff": max(abs(a - b) / abs(b) for a, b in zip(q["meta"][0]["loss"], q["meta"][1]["loss"])),
            "metrics": [m["metrics"] for m in q["meta"]],
            "A_all": agg(lambda x: x["AB"] == "A"),
            "B_all": agg(isB), "B_loop_6_17": agg(lambda x: isB(x) and loop(x)),
            "B_other_layers": agg(lambda x: isB(x) and x["layer"] is not None and not loop(x)),
            "B_lm_head": agg(lambda x: isB(x) and x["layer"] is None),
            "B_prelude_0_5": agg(lambda x: isB(x) and x["layer"] is not None and x["layer"] < 6),
            "B_coda_18_23": agg(lambda x: isB(x) and x["layer"] is not None and x["layer"] >= 18),
            "B_attn_loop": agg(lambda x: isB(x) and loop(x) and x["module"].startswith("attn")),
            "B_attn_other": agg(lambda x: isB(x) and not loop(x) and x["layer"] is not None and x["module"].startswith("attn")),
            "B_mlp_loop": agg(lambda x: isB(x) and loop(x) and x["module"].startswith("mlp")),
            "B_mlp_other": agg(lambda x: isB(x) and not loop(x) and x["layer"] is not None and x["module"].startswith("mlp")),
            "pooled_entrywise_rel": q["pooled_rel"],
            "per_layer_rel_fro_diff": [math.sqrt(sum(x["diff_fro"] ** 2 for x in rows if isB(x) and x["layer"] == l)) /
                                       math.sqrt(sum(x["fro"] ** 2 for x in rows if isB(x) and x["layer"] == l)) for l in range(24)],
        }
        for grp in ("attn", "mlp"):
            res["test4"][f"per_layer_rel_fro_diff_{grp}"] = [
                math.sqrt(sum(x["diff_fro"] ** 2 for x in rows if isB(x) and x["layer"] == l and x["module"].startswith(grp))) /
                math.sqrt(sum(x["fro"] ** 2 for x in rows if isB(x) and x["layer"] == l and x["module"].startswith(grp)))
                for l in range(24)]
        plot(res["test4"])
    (OUT / "tables.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items()}, indent=1, default=str)[:12000])


def plot(t4):
    import matplotlib.pyplot as plt
    from mlstyle import figsize
    from mlstyle import mpl as ms
    ms.use("blog")
    names = {"All modules": "per_layer_rel_fro_diff", "Attention": "per_layer_rel_fro_diff_attn",
             "MLP experts": "per_layer_rel_fro_diff_mlp"}
    col = ms.color_map(list(names))
    fig, ax = plt.subplots(figsize=figsize("blog"))
    ax.axvspan(5.5, 17.5, color="#16181d", alpha=0.06, lw=0)
    ax.text(11.5, 0.97, "Looped layers 6 to 17", transform=ax.get_xaxis_transform(), ha="center", va="top",
            fontsize=8, color="#5b5f6a")
    for n, k in names.items():
        ax.plot(range(24), t4[k], color=col[n], label=n)
    ms.ref_line(ax, BF16_EPS, "bfloat16 epsilon, 0.0078", side="left", below=False)
    ms.titles(ax, "Two identical gradient computations differ below layer 20",
              ylabel="Relative difference of the B gradient")
    ax.set_xlabel("Layer")
    ax.set_ylim(bottom=0)
    ms.legend_key(ax, col)  # all lines end at 0, so end labels would collide
    ms.save(fig, str(OUT / "grad_diff_by_layer"))


def main():
    cmd = sys.argv[1]
    {"regen": regen, "p12": p12, "p3": p3, "p4": p4, "analyze": analyze}[cmd]()


if __name__ == "__main__":
    main()

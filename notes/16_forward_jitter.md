# 16. Run-to-run jitter of the sampler's forward pass

**Result.** Identical sampling requests to the untuned model returned bit-identical log-probabilities on every repeat. This held for all 2880 calls, every condition and all three request modes. The spread across repeats is exactly $0$ for every prompt at every hop count. So this probe finds no forward-pass jitter in the sampler that could grow with depth. The divergence of identical training replays (note 14) has to come from somewhere other than the sampler's forward pass on identical requests.

Script `scripts/18_forward_jitter.py`. Outputs in `artifacts/forward_jitter/` are `raw_last1.json`, `raw_full.json` and `raw_burst.json` (every repeat of every call), `tables.json`, `jitter.png`, `sdk_log.txt` and `errors.json`.

## Question

Inkling 2 Mini runs layers 6 to 17 three times with shared weights. Small numerical differences between runs might be amplified by a deeper computation. If so, the run-to-run jitter of the answer log-probability should grow with the number of hops $k$ in the pointer-chasing task (note 06). The reverse-lookup control from note 07 is a one-hop task of similar difficulty.

## What exists in the SDK (tinker 0.40.1)

`SamplingClient.sample(prompt, num_samples, sampling_params, ...)` has these logprob options.

- `include_prompt_logprobs=True` returns the log-probability of each prompt token given the tokens before it.
- `topk_prompt_logprobs=K` returns the top $K$ token ids and log-probabilities at each prompt position. The server allows at most 20 (note 06).
- `prompt_logprobs_last_n=N` scores only the last $N$ prompt positions. The docstring says the server can then serve the earlier prefix from its prefix cache.
- `target_prompt_logprobs` returns log-probabilities of chosen token ids at each position.
- `prompt_alt_tokens_k` draws $k$ alternative tokens at each prompt position.
- `topk_sample_logprobs=K` returns top-$K$ log-probabilities for sampled tokens. Each `SampledSequence` also carries per-token `logprobs`.
- `SampleResponse.prompt_cache_hit_tokens` reports how many prompt tokens were served from the prefix cache.

`SamplingClient.compute_logprobs(prompt, prompt_logprobs_last_n=None)` returns prompt log-probabilities without sampling. This probe did not use it.

## Method

Each prompt is the note 06 prompt followed by "Answer:" and the correct letter token, so the last prompt position scores the answer. Every call is

```python
s.sample(ModelInput.from_ints(ids), 1,
         SamplingParams(max_tokens=1, temperature=0.0, seed=0),
         include_prompt_logprobs=True, topk_prompt_logprobs=20,
         prompt_logprobs_last_n=1)   # omitted in full mode
```

on `thinkingmachines/Inkling-2-Mini:peft:65536:free`, with a sampling client from `create_sampling_client(base_model=...)`. No training client was created. The conditions are $k \in \{1, 2, 3, 4, 6\}$ and the one-table reverse lookup, with 20 prompts each and $R = 8$ repeats per prompt.

There were three modes.

| Mode | Prompts | How the 8 repeats were sent | Scored positions |
|---|---|---|---|
| last1 | seed 7 | Interleaved. Pass $r$ sends all 120 prompts once, in shuffled order, 4 calls in flight. | Answer position only |
| full | seed 7 | Same as last1, after last1 had finished | Every prompt position |
| burst | seed 8, not used before | All 8 submitted as concurrent futures in the same moment | Answer position only |

Seed 2026 is reserved for eval and was not used. A pilot of 72 calls on the first 2 seed-7 prompts per condition ran first, and its outputs were deleted. Those 12 prompts were therefore already cached when last1 started.

Per prompt the script records the standard deviation and the max minus min over repeats of the correct-token log-probability $\log p(y)$. It records the same two statistics for the top-two margin $\log p_{(1)} - \log p_{(2)}$, which equals the logit difference exactly, and for the correct-token margin $\log p(y) - \max_{t \ne y,\, t \in \text{top-20}} \log p(t)$. It also checks whether the full top-20 vectors are equal across repeats.

## Results

Every one of the 360 prompt-mode pairs gave 8 equal float values for $\log p(y)$, and 8 equal top-20 vectors (ids and log-probabilities). The standard deviation and the max minus min are $0$ for every prompt. The median and 90th percentile over prompts are both $0$ in every cell below.

| Condition | Prompt tokens | Median $\log p(y)$, seed 7 | Median top-two margin, seed 7 | Median $\log p(y)$, seed 8 | SD of $\log p(y)$, median and p90, all modes | Prompts bit-identical |
|---|---|---|---|---|---|---|
| $k=1$ | 173 | $-0.02$ | $4.62$ | $-0.02$ | $0$, $0$ | 60 of 60 |
| $k=2$ | 173 | $-1.07$ | $0.95$ | $-0.95$ | $0$, $0$ | 60 of 60 |
| $k=3$ | 173 | $-4.09$ | $0.74$ | $-5.04$ | $0$, $0$ | 60 of 60 |
| $k=4$ | 173 | $-4.70$ | $1.17$ | $-4.96$ | $0$, $0$ | 60 of 60 |
| $k=6$ | 173 | $-4.63$ | $0.72$ | $-4.41$ | $0$, $0$ | 60 of 60 |
| Reverse lookup | 154 | $-1.12$ | $0.88$ | $-0.93$ | $0$, $0$ | 60 of 60 |

"Prompt tokens" counts the tokens before the answer token and is the same for every prompt in a condition. "Prompts bit-identical" counts 20 prompts in each of the three modes.

Further checks.

- **Cache misses agree with cache hits.** In last1, 95 prompts had one call with `prompt_cache_hit_tokens` equal to 0, always the first. The other 7 calls reused 128 cached prefix tokens. The uncached call returned the same values as the cached calls. In burst, 50 prompts had exactly one uncached call, also identical to the rest.
- **The answer position is always recomputed.** The cache covered 128 tokens and the prompts are 154 or 173 tokens long. So the last 26 or 45 positions, including the answer position, ran through every layer on every call.
- **Whole prompt.** In full mode, all 20380 scored prompt positions (over 120 prompts) gave equal values on all 8 repeats. Every full-mode call reported 128 cached tokens.
- **Across modes.** last1 and full scored the same seed-7 prompts. Their $\log p(y)$ values agree exactly for all 120 prompts.
- **Burst timing.** The 8 burst calls for a prompt finished within a median of 0.05 s of each other (max 2.4 s).
- **Calls.** 2880 calls, no failed attempts, 1734 s wall time.

`jitter.png` plots max minus min against mean $\log p(y)$, one panel per mode and one dot per prompt, coloured by condition. Every dot is at $0$. Because the jitter is zero everywhere, the planned confidence-adjusted comparison has nothing to separate. The regression in `tables.json` is not fitted, since no prompt has a nonzero spread.

## What this shows and what it does not

It shows that the sampler's forward pass, for identical requests, is deterministic at the precision of the returned float32 values. This held with and without prefix-cache hits, across interleaved and concurrent submission, and for 1 to 6 hops. There is no jitter here to grow with $k$.

It does not show the following.

- **Training determinism.** The training path (`forward_backward`, optimizer step) is a separate service and may use different kernels. The replay divergence from note 14 is consistent with nondeterminism there. A direct test would repeat `forward` on a training client with a fixed adapter, which this probe was not allowed to do.
- **The first 128 tokens under different batching.** In 70 of 120 burst prompts, all 8 calls hit the cache even though the prompts were new. Why that happened is not known. So the prefix key-value states were often computed once and shared, and the cold-prefix comparison rests on the 95 plus 50 single uncached calls.
- **Batch composition.** The client cannot see or control how the server batches requests, so it is unknown whether any two calls ran in different batch shapes.
- **Adapters and other settings.** Only the base model at effort 0 with temperature 0 was tested.

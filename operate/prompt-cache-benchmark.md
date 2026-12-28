# Prompt caching under concurrent load

The main matrix ran on an Apple M5 Max with 128 GiB of unified memory, MLX 0.33.0,
MLX-LM 0.32.2 and BF16 Qwen3-0.6B. Each arm used four measured bursts, with one
follow-up per concurrent client in each burst. The documents are synthetic.

## Separate document per client

The pairs below show cache disabled → 32 entries with an 8 GiB byte budget.
Full reuse means the server reported at least 95% of prompt tokens cached.
Request latency excludes the initial priming request.

| Approx. prompt tokens | Clients | Median first text (s) | Slowest first text (s) | Median burst output (tokens/s) | Full reuse with cache | Sampled peak (GB) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4,000 | 1 | 0.223 → 0.067 | 0.228 → 0.070 | 80 → 137 | 4/4 | 2.8 → 6.2 |
| 4,000 | 4 | 0.727 → 0.180 | 0.739 → 0.200 | 129 → 282 | 16/16 | 6.4 → 15.0 |
| 4,000 | 8 | 1.583 → 0.399 | 1.588 → 0.402 | 129 → 320 | 32/32 | 11.4 → 17.0 |
| 16,000 | 1 | 1.403 → 0.199 | 1.475 → 0.204 | 19 → 64 | 4/4 | 5.8 → 12.3 |
| 16,000 | 4 | 5.795 → 4.373 | 6.017 → 7.051 | 20 → 19 | 11/16 | 16.0 → 25.8 |
| 16,000 | 8 | 13.803 → 16.948 | 14.040 → 18.669 | 17 → 14 | 7/32 | 33.7 → 52.3 |

At eight clients and 16K tokens, the 8 GiB setting increased median follow-up
latency by 23%. The server reported 14.74 GB of saved KV cache after the last
burst. The 8 GiB threshold equals 8.59 GB. In the checked server path the
byte-budget trim runs when requests join the batch, subtracting active KV
bytes. The cache constructor receives the entry count, and the completion
path inserts finished entries without running that trim. These observations
provide a batched workload for the existing
[byte-limit issue](https://github.com/ml-explore/mlx-lm/issues/1390) and
[proposed fix](https://github.com/ml-explore/mlx-lm/pull/1392).

Raw measurements are in [the private-document JSONL](../results/prompt-cache-private.jsonl).

### PR #1392 at eight clients

Each arm ran four matched bursts of eight separate 16K-token documents on
the same M5 Max and MLX 0.33.0. Both used 32 cache entries and an 8 GiB
byte budget. The control ran upstream `bd0c171`. The other arm used the
same revision with the server diff from [PR #1392](https://github.com/ml-explore/mlx-lm/pull/1392)
(`8dd3010`) applied verbatim. GitHub's precomputed test merge used an older
base, so applying the diff isolates the PR's effect on current main.

| Metric | Main | Main with PR #1392 |
| --- | ---: | ---: |
| Maximum retained KV after a burst | 13.73 GiB | 6.86 GiB |
| Retained entries after each burst | 8 | 4 |
| Median cold first text | 11.82 s | 12.29 s |
| Median follow-up first text | 15.20 s | 14.78 s |
| Slowest follow-up first text | 15.54 s | 16.47 s |
| Median follow-up burst output | 15.48 tokens/s | 15.46 tokens/s |
| Follow-ups with at least 95% reuse | 5/32 | 6/32 |
| Fraction of follow-up prompt tokens reused | 15.6% | 18.7% |
| Sampled MLX memory peak | 52.29 GB | 46.16 GB |

The fix enforced the retained-cache budget at all nine post-burst snapshots,
including warm-up. Four complete entries fit under 8 GiB for this model and
prompt length. Active KV and allocator memory contribute separately to the
sampled MLX peak. The PR gave a slightly lower median and a higher worst
follow-up latency. Burst throughput was nearly identical. Median cached
tokens per follow-up were 1.5 in both arms. Each variant had one server run,
and concurrent request admission can change which clients find their cache.

Use the same course environment and set `PYTHONPATH` to the installed
MLX-LM build for each variant. The comparison used
`measure(16000, 8, 4, "private", 32, 8, record_cache=True)` from
`operate.prompt_cache`. [Main data](../results/prompt-cache-1392-main.jsonl)
· [PR data](../results/prompt-cache-1392-pr1392.jsonl)

### PR #1392 on M3 Max at four clients

Both arms ran on a 36 GiB M3 Max with MLX 0.33.0, the same BF16 Qwen3-0.6B
weights, and the same upstream revision and server diff as the M5 comparison.
Each arm used four measured bursts of four separate 16K-token documents,
32 cache entries, and an 8 GiB byte budget.

| Metric | Main | Main with PR #1392 |
| --- | ---: | ---: |
| Maximum retained KV after a burst | 6.86 GiB | 6.86 GiB |
| Retained entries after each burst | 4 | 4 |
| Median cold first text | 22.98 s | 22.97 s |
| Median follow-up first text | 12.36 s | 12.49 s |
| Slowest follow-up first text | 21.86 s | 26.40 s |
| Median follow-up burst output | 7.23 tokens/s | 7.24 tokens/s |
| Follow-ups with at least 95% reuse | 12/16 | 11/16 |
| Fraction of follow-up prompt tokens reused | 74.9% | 68.7% |
| Sampled MLX memory peak | 26.51 GB | 27.77 GB |

Both variants retained four entries and stayed below 8 GiB at all nine
post-burst snapshots. This workload did not reproduce the eight-client
overflow on main. Median follow-up latency and burst throughput were similar.
The patched run had one fewer near-full hit and a slower worst follow-up.
The four bursts per variant and changing host memory conditions limit the
comparison of worst-case latency.

The control ran first. System swap in use grew from 12.39 to 23.72 GiB during
the control and from 23.72 to 24.57 GiB during the patched run. Both M3 runs
bypassed the loopback HTTP server's reverse DNS lookup during startup after
it exceeded the harness readiness timeout. The change was local to the
benchmark processes.

The M3 test used `measure(16000, 4, 4, "private", 32, 8, record_cache=True)`.
[M3 main data](../results/prompt-cache-1392-m3-main.jsonl)
· [M3 PR data](../results/prompt-cache-1392-m3-pr1392.jsonl)

### Larger budget at four clients

At 16K tokens and four clients, increasing the byte budget from 8 GiB to
16 GiB raised full reuse from 11/16 to 16/16. Median latency fell from
4.373 s to 0.805 s and the slowest request fell from 7.051 s to 0.820 s.
Median burst output rose from 19.4 to 88.7 tokens/s. Sampled MLX peak rose
from 25.8 GB to 31.0 GB. This targeted repeat used the same four
document and question sets. [Larger-budget JSONL](../results/prompt-cache-budget-16gib.jsonl)

## Shared document

With eight clients asking different questions about one primed 16K-token
document, the 8 GiB cache lowered median first text from 13.538 s to 11.205 s.
Four clients in every burst reused 16,010 of 16,030 prompt tokens. The other
four reused zero. The slowest follow-up took 13.714 s with caching and 13.683 s
with caching disabled. Median burst output was 17.2 tokens/s with caching and
17.5 tokens/s with caching disabled. Sampled MLX peak rose from 30.8 GB to
46.5 GB. This workload also exceeded the configured byte threshold after
completion, with 14.74 GB of saved KV. [Shared-document JSONL](../results/prompt-cache-shared.jsonl)

## Reproduce

Run from the Inference Speedrun checkout after installing its dependencies and downloading the course's Qwen3-0.6B weights. These commands create new output files. Use a fresh output path for each repeat.

```sh
uv run -m operate.prompt_cache --output results/prompt-cache-private.jsonl
uv run -m operate.prompt_cache --words 16000 --users 8 --sharing shared \
  --output results/prompt-cache-shared.jsonl
uv run -m operate.prompt_cache --words 16000 --users 4 --cache-gib 16 \
  --output results/prompt-cache-budget-repeat.jsonl
```

The benchmark starts a fresh loopback MLX-LM server per arm with 0 or 32 cache entries and an 8 GiB prompt-cache budget. It uses the course's Qwen3 template with thinking disabled. The course wrapper measures memory, caps the MLX allocator's spare cache at 4 GB, and widens the HTTP listener backlog to accommodate simultaneous submissions. The server uses the released MLX-LM inference and cache implementations. The course's optional eager-copy patch is disabled.

Each arm loads the model and runs one unmeasured warm-up burst. In each measured round, every client submits a new document, then submits the same document with a different question. In the shared case, one streamed request primes the document before all clients submit different questions at once. Both arms use the same deterministic documents and questions, a temperature of zero and a 32-token output limit. Cache-arm order alternates across private cells.

Latency measures client time from issuing the HTTP request to the first nonempty answer-text chunk. Cached tokens come from the server's streaming usage event. Burst throughput counts completion tokens across clients and divides by the time from the first request start to the last answer-text chunk. Memory is the wrapper's sampled high-water mark of MLX active plus allocator-cached memory over the whole server process, including warm-up. It excludes other process memory. Reported cache-entry bytes describe logical cache size and are not a measurement of resident memory.

The larger-budget check ran only the 32-entry arm. The third command also reruns
the zero-entry control for convenience.

## Upstream contribution

The [MLX-LM server benchmark](https://github.com/ml-explore/mlx-lm/blob/bd0c171d51c5791b9640688ae23b915cf3fdf4b5/benchmarks/server_benchmark.py) already accepts a prompt file and a concurrency setting. The [local patch](../results/mlx-lm-server-benchmark.patch) adds an opt-in `--report-prompt-cache` switch to that benchmark. It requests streaming usage, records prompt and cached tokens per request, and adds aggregate token reuse and first answer-text latency. An explicit miss reports zero. Unavailable usage reports null. The benchmark's default output remains compatible.

The patch is based on MLX-LM commit `bd0c171d51c5791b9640688ae23b915cf3fdf4b5`. It includes three tests covering successful reuse, zero versus missing usage, and default output. MLX-LM's [contribution guide](https://github.com/ml-explore/mlx-lm/blob/bd0c171d51c5791b9640688ae23b915cf3fdf4b5/CONTRIBUTING.md#ai-usage-policy) permits AI-assisted code with disclosure and requires contributor-authored submission text.

I ran the patched client against that upstream revision with a primed 4K-token
prefix and four concurrent follow-ups. It reported usage for all four and
99.7% aggregate token reuse. A separate burst of eight cold 16K requests against
the same revision and an 8 GiB cache budget left 14.74 GB of saved KV after
every stream completed. This is evidence for adding a concurrent-burst case
to the existing byte-limit work. [Upstream run data](../results/prompt-cache-upstream-smoke.json)

From an MLX-LM checkout at that commit, apply the patch and run the client tests:

```sh
git apply /path/to/inference-speedrun/results/mlx-lm-server-benchmark.patch
uv run --no-project --with aiohttp --with tqdm python -m unittest discover -s benchmarks
```

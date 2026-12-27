---
---

# Inference Speedrun

Learn how LLM inference works by running a complete Qwen3 engine on your Mac and tracing how it generates one token at a time. See what each layer does, measure where the time goes, then use what you learn to tune, serve, or extend the engine.

This hands-on course is for developers who can read Python and have an Apple silicon Mac. It assumes no machine learning background.

[Start here on the course site](https://subashram.github.io/inference-speedrun/start-here/)

## Where to start

[Set up your Mac](#set-up) and run the starter engine. Then follow the work from the prompt to the next token.

1. [From text to the next word](lessons/1-next-word.md) follows tokens through the model to the scores it uses to pick the next token.
2. [Inside one layer](lessons/2-inside-a-layer.md) shows how attention and the MLP work. Then read the [starter engine](engines/000_baseline.py) to see how those pieces fit together.

The [Layers track](layers/README.md) takes the same MLP through NumPy, MLX, Metal, and Core ML so you can see how the software and hardware affect the cost of the work.

After the two lessons, start with [Tune](#tune-make-it-30-times-faster) to profile the engine and test changes against measured bottlenecks. [Operate](#operate-serve-real-people) applies the same approach to latency, concurrency, and memory under load. [Build](#build-write-your-own-gpu-code) takes you into writing and tuning GPU kernels.

![Everyone starts with two lessons, then picks Build, Tune or Operate.](diagrams/paths.svg)

| Path | You want to | Available now | Planned |
|---|---|---|---|
| **Tune** | Make a model faster and prove it | [Four lessons](#tune-make-it-30-times-faster), then [the speedrun](#the-speedrun) | Speculative decoding |
| **Build** | Write your own engine or GPU code | [Layers track](layers/README.md), then [three lessons](#build-write-your-own-gpu-code) | |
| **Operate** | Measure and improve serving on one Mac | [Seven lessons](#operate-serve-real-people) and a final exercise | Logins, encryption and serving beyond one Mac |

## Tune: make it 30 times faster

**30× versus the starting engine.** On an M5 Max with real Qwen3-0.6B weights, the short chat and long-document question took 7.03 s total with the starter `000_baseline` engine in FP32 and 0.23 s with `011_all_together` in BF16. That measures the full Tune progression, including the switch to BF16.

**Matched BF16 versus `mlx-lm`.** For the same two jobs, both engines used those weights in BF16. Each cell shows the median time from each of two benchmark runs.

| Mac | `011_all_together` | BF16 `mlx-lm` |
|---|---:|---:|
| M5 Max | 0.232 s / 0.238 s | 0.251 s / 0.243 s |
| M3 Max | 0.587 s / 0.580 s | 0.586 s / 0.581 s |

Timing ranges overlapped in all four runs. Both engines generated identical tokens and had identical text loss on each Mac. [Benchmark records](results/runs.jsonl)

The lessons take you through the changes one at a time so you can measure what each one buys you.

1. [Where the time goes](tune/1-where-the-time-goes.md)
2. [The KV cache](tune/2-the-kv-cache.md)
3. [Smaller numbers](tune/3-smaller-numbers.md)
4. [Closing the gap](tune/4-closing-the-gap.md)

You write the code yourself, with hints if you want them. Our versions are kept apart in [solutions/](solutions/README.md).

## Build: write your own GPU code

You tune a Metal kernel and measure how it compares with MLX, then test whether sharing work with the Neural Engine helps. In the M5 Max example, the starter kernel took 54 times as long as MLX on the 2,048-token MLP workload. The tuned kernel matched MLX within measurement noise.

1. [Your first GPU kernel](build/1-your-first-kernel.md)
2. [Matrix hardware](build/2-matrix-hardware.md)
3. [Sharing the work](build/3-sharing-the-work.md)

The Metal matrix-call exercise also ran on an M3 Max. For eight MLP steps at 2,048 tokens, the tiled kernel took 41.14 ms, the Metal matrix call took 35.81 ms, and MLX took 36.83 ms. All six implementations passed the NumPy comparison. In two full-engine BF16 runs, the custom kernel was about 1% slower than the built-in MLX path and passed the text-loss check. [M3 Max exercise results](build/2-matrix-hardware.md#run-the-same-kernel-on-an-m3-max)

Do the first three steps of the [Layers track](layers/README.md) before you start. The full-engine exercise in Build 2 uses your engine from [Tune 4](tune/4-closing-the-gap.md).

## Operate: serve real people

**How many people can one Mac serve?** After the two foundation lessons, run the local `mlx-lm` server through the repo’s teaching wrapper. Use the load tester to measure latency, concurrency, and memory, then measure what changes when you adjust the setup.

The [Tune-to-Operate exercise](operate/1-what-slow-feels-like.md#from-tune-to-serving) uses a profile to predict what happens when prompts get longer. In two one-user trials on an M5 Max, typical first-token latency rose from 0.04–0.06 s for chat to 0.21 s for documents. Typical writing speed was 150–152 tokens/s for chat and 181 tokens/s for documents. [Load-test records](results/load.jsonl)

1. [What "slow" feels like](operate/1-what-slow-feels-like.md)
2. [More than one user](operate/2-more-than-one-user.md)
3. [Running out of memory](operate/3-running-out-of-memory.md)
4. [The long prompt problem](operate/4-the-long-prompt-problem.md)
5. [Don't read it twice](operate/5-dont-read-it-twice.md)
6. [Choosing a setup](operate/6-choosing-a-setup.md)
7. [Keeping it running](operate/7-keeping-it-running.md)

Operate 6 uses Ollama and a second model to compare speed and answer quality. The example uses `gpt-oss:20b`, a 13.8 GB download suited to Macs with 32 GB of memory or more. You can use a smaller model. Finish by testing a workload of your choice and writing a [runbook](operate/runbook.md). [Final exercise](operate/final-exercise.md)

## The speedrun

You start with a complete Qwen3-0.6B engine in [one short file](engines/000_baseline.py). It gives correct answers, slowly. Your job is to beat it, and to explain why each change did or didn't help.

You need an Apple silicon Mac and [uv](https://docs.astral.sh/uv/). The project requires Python 3.11 or later.

## Set up

```bash
uv sync
uv run hf download Qwen/Qwen3-0.6B config.json model.safetensors tokenizer.json --revision c1899de289a04d12100db370d81485cdf75e47ca --local-dir models/Qwen3-0.6B
uv run pytest
uv run -m lessons.lesson1 "The capital of Japan is"
```

The last command runs the starter engine through a short completion. Look for `Tokyo` in the generated text.

The Qwen3 download is about 1.5 GB. Download it before running the tests to include the checks that use the real model. For a timing-only speedrun, add `--random` to a `bench.py` command to use random weights with the same shapes. Real weights are required to check the text loss of 16-bit or 4-bit engines.

## The loop

1. **Copy** the current record to a new numbered file, such as `engines/002_kv_cache.py`.
2. **Predict** how much faster it will be, and write down why. Do this before you measure.
3. **Change one thing.**
4. **Test** with `uv run pytest`. New files are picked up automatically.
5. **Measure** against the record (about a minute):
   ```bash
   uv run bench.py 002_kv_cache --against 001_last_logits --predict 5
   ```
6. **Explain** the result in [LOG.md](LOG.md), especially if you guessed wrong. Then keep it or reject it.

Rejected attempts stay in the log and in `engines/`. They are often the most useful ones. To see exactly what an attempt changed, compare two files:

```bash
diff engines/000_baseline.py engines/001_last_logits.py
```

## The rules

- **The clock** is the total time for a short chat plus a question about a long document. Lower wins.
- **Check the output.** The benchmark checks that tokens are repeatable and match `000_baseline` on both prompts. For changes that can alter the tokens, such as 4-bit weights, set `LOSSY = True`. These runs still have to be repeatable, and their loss on real text can be at most 1% above the baseline.
- **Too close to call means no.** If the runs overlap, it isn't a win.
- **Compare within one Mac.** The benchmark re-times both engines with the same inputs. Match the checkpoint and precision when comparing implementations. When testing a precision change, record the formats and check the effect on quality.

## Know the limit first

```bash
uv run ceiling.py
```

For single-token generation in this dense model, the GPU streams the weights for each new token. The script divides measured GPU read bandwidth by weight size to estimate the best-case writing speed when memory bandwidth is the bottleneck. During prompt processing, many tokens can reuse each weight read, so arithmetic can matter more.

## Ideas to try

Roughly in order. Each comes with a question to answer before you start. The [Tune lessons](#tune-make-it-30-times-faster) guide you through the first six.

| Idea | Ask yourself first |
|---|---|
| KV cache: remember earlier tokens' keys and values | Which of the clock's two jobs gains more? Does the first token get faster? |
| Built-in kernels: `mx.fast.rms_norm`, `rope`, `scaled_dot_product_attention` | Which one matters most? Swap them one at a time |
| Preallocate the cache instead of growing it | What does growing it cost at 2,000 tokens? At 20,000? |
| 16-bit weights | How much faster should `ceiling.py` say it is? If it's slower, print `.dtype` after every step |
| 4-bit weights: `mx.quantize`, `mx.quantized_matmul` | Which layers can you shrink before quality drops? |
| Start the next token before reading the last: `mx.async_eval` | How long does the GPU sit idle between tokens? |
| Read long prompts in chunks | Does it cost time to save memory? |
| Speculative decoding: guess several tokens, check them together | How many guesses must be right to break even? |
| Your own Metal kernel: `mx.fast.metal_kernel` | What can you do that MLX doesn't already? |
| Use other parts of the chip, as Frankenstein does | Is moving the data cheaper than just using the GPU? |

`engines/mlx_lm_reference.py` runs Apple's mlx-lm on 32-bit weights. Use the BF16 reference when comparing against the BF16 solution.

```bash
uv run bench.py solutions/011_all_together --against mlx_lm_reference_bf16 --predict 1
```

If you have two Macs, run the same attempt on both. An M5 has matrix hardware in its GPU that an M3 lacks, so a win on one can be a loss on the other.

## A trap we already hit

On M5 chips, MLX speeds up "32-bit" matrix multiplies by quietly using fewer bits. Our measured error was about 0.0008 instead of 0.0000003. It isn't used when multiplying a single row, so a correct KV cache could fail the output check. [common.py](common.py) turns it off with `MLX_ENABLE_TF32=0`, which also makes 32-bit prompt reading slower here than in stock MLX.

## Look underneath

Everything above uses MLX. To see what it does for you, [layers/](layers/README.md) runs one piece of Qwen3 in NumPy, MLX, Metal and Core ML, including on the Neural Engine. It's a good place to go before writing your own Metal kernel, and you can start it at any time.

## If you get stuck

- [llama2.c](https://github.com/karpathy/llama2.c): Karpathy's whole Llama 2 engine in one C file. Good to read before you start.
- [tiny-llm](https://skyzh.github.io/tiny-llm): a guided course that builds a Qwen3 server on Apple silicon. Use it when you want an idea explained step by step.

## What's here

| File | Purpose |
|---|---|
| `lessons/` | Guided lessons, each with a script to run |
| `diagrams/` | The pictures in the lessons, and the script that draws them |
| `engines/` | One file per attempt |
| `tune/` | Lessons on making it faster, and a tool that shows where the time goes |
| `solutions/` | Our engines and GPU kernels for the Tune and Build lessons. Spoilers! |
| `build/` | Lessons on writing GPU code and sharing work between chips |
| `layers/` | One piece of the model in NumPy, MLX, Metal and Core ML |
| `operate/` | Lessons on serving people, with a test server, load tester, quality check and failure drills |
| `LOG.md` | Predictions, results and explanations |
| `bench.py` | Times two engines and checks the output |
| `ceiling.py` | Estimates the speed limit of your Mac |
| `run.py` | Chat with an engine |
| `tests/` | Quick correctness checks |
| `results/` | Every benchmark run, in full |

## Contributing

See the [contribution guide](CONTRIBUTING.md) for lesson and engine changes and the [security policy](SECURITY.md) for private reports.

## License

The course code, lessons, and diagrams are available under [Apache License 2.0](LICENSE). The Qwen3-0.6B files are downloaded separately and carry their [upstream license](https://huggingface.co/Qwen/Qwen3-0.6B/blob/c1899de289a04d12100db370d81485cdf75e47ca/LICENSE).

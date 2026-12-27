---
title: Inference Speedrun
home: true
---

# Learn LLM inference by running it

<p class="intro">Run a small Qwen3 engine on your Mac, trace how it generates a token, and measure what attention and the MLP each cost. Then use what you learn to tune, serve, or extend the engine.</p>

<a class="button" href="{{ '/start-here/' | relative_url }}">Start here</a>

The exercises are for developers who can read Python and have an Apple silicon Mac. They assume no machine learning background.

## After the foundations

- **[Tune](tune/1-where-the-time-goes.md)** · Profile the engine, predict a speedup, and measure one change at a time. See the [matched-BF16 comparison on M3 Max and M5 Max](README.md#tune-make-it-30-times-faster).
- **[Operate](operate/1-what-slow-feels-like.md)** · Load-test a local inference server and see how latency, concurrency, and memory change.
- **[Build](build/1-your-first-kernel.md)** · Start with the [Layers track](layers/README.md), then write and tune a Metal kernel.

[See all lessons and benchmark results](README.md)

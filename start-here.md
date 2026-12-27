---
title: Start here
permalink: /start-here/
---

# Start here

Run the Qwen3 starter engine, then follow a token through the model and look inside one layer.

## 1. Set up your Mac

You’ll need Apple silicon, Python 3.11 or later, and [uv](https://docs.astral.sh/uv/). Clone the course so you can run the examples.

```bash
git clone https://github.com/subashram/inference-speedrun.git
cd inference-speedrun
```

Follow the [setup commands](README.md#set-up) to install dependencies, download the pinned Qwen3 weights, and run the starter engine. The model download is about 1.5 GB. The smoke test should complete “The capital of Japan is” with `Tokyo`.

## 2. Follow the next token

In [From text to the next word](lessons/1-next-word.md), run the first lesson and see how text becomes tokens, vectors, and scores. Try a different prompt and see how the next-token scores change. Allow about 20 minutes.

## 3. Look inside a layer

In [Inside one layer](lessons/2-inside-a-layer.md), run the next lesson and inspect what attention and the MLP do. Change the prompt or attention head and see what changes. Allow about 30 minutes.

Next, use [Where the time goes](tune/1-where-the-time-goes.md) to profile the engine and choose one bottleneck to investigate.

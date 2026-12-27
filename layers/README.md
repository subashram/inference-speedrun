---
---

# One job, every layer

The speedrun asks how to make an engine faster. This track asks what is underneath it.

You take one piece of Qwen3, the `mlp` step, and run it through each of Apple's layers. It's a good piece to study because it is short, every layer of the model uses it, and nearly all of it is matrix multiplication.

![MLX sits on Metal, which drives the GPU; Core ML is a separate path that picks the hardware.](../diagrams/stack.svg)

Core ML is not a layer between MLX and Metal. It's a separate path, and Apple's main public route to the Neural Engine.

## Run it

Guess the fastest version for 1 token (like writing) and for 2,048 tokens (like reading a prompt), then:

```bash
uv run -m layers.compare --one numpy --many coreml-neural
```

It takes about half a minute. Every answer is checked against 32-bit NumPy and must be within 1%.

## The steps

Read the files in order. Each one is short.

| Step | File | Look for |
|---|---|---|
| 1 | [NumPy](step1_numpy.py) | The math, and nothing else |
| 2 | [MLX](step2_mlx.py) | Almost the same code. When does the work actually happen? |
| 3 | [Metal, the simple way](step3_metal.py) | One GPU thread per output number |
| 4 | **Metal, tuned: yours to write** | See below |
| 5 | [Core ML](step5_coreml.py) | You describe the model, then lose control of how it runs |

## Results on one M5 Max

Eight MLP steps in a row. **Stop here and guess before you read on.**

<details>
<summary>Show the results</summary>

| Version | 1 token | 2,048 tokens |
|---|---|---|
| NumPy, CPU | 2.25 ms | 194 ms |
| **MLX, GPU** | **0.63 ms** | **6.4 ms** |
| Metal, simple | 2.65 ms | 347 ms |
| Core ML, CPU | 0.97 ms | 101 ms |
| Core ML, GPU | 1.18 ms | 8.9 ms |
| Core ML, Neural Engine | 1.10 ms | 23.5 ms |

NumPy uses 32-bit numbers and the rest use 16-bit, so NumPy moves twice as much data.

**Using the GPU isn't enough.** Our simple Metal code runs on the same GPU as MLX and is 54 times slower on 2,048 tokens. It's even slower than NumPy on the CPU. How the work is arranged matters more than where it runs.

**One token is a different problem.** Going from 1 token to 2,048 is 2,048 times more math, but MLX takes only 10 times longer. With one token, the time goes on reading 151 MB of weights and starting the job. With many tokens, each weight is read once and used over and over.

**The gap closes for one token.** MLX is 30 times faster than NumPy on the long input, but under 4 times faster here. Raw math power doesn't help much when the chip is waiting for memory.

**The Neural Engine wasn't the fastest here.** It beat the CPU by a wide margin on the long input, but the GPU beat it. Its main selling point is using less power, which this test doesn't measure. On a Mac with a smaller GPU the order could change.

</details>

## What does each layer cost?

The results above mix two things: the math, and everything around it. Describing the job, handing it over, starting it and hearing back all take time, and none of it is math.

To see that part alone, we shrink the matrices until there's almost no math left and time what remains. **Guess first:** when MLX handles one token, what percentage of the time is overhead?

```bash
uv run -m layers.overhead --predict 20
```

<details>
<summary>Show the results</summary>

```text
Apple M5 Max, 8 MLP steps

               Getting                      1 token                2,048 tokens
                 ready        Overhead        Total      Overhead         Total     Overhead
numpy             3 ms         0.03 ms      2.24 ms            1%      187.7 ms          <1%
mlx              23 ms         0.37 ms      0.62 ms           60%        6.4 ms           6%
metal            18 ms         0.37 ms      2.62 ms           14%      347.7 ms          <1%
coreml-cpu      528 ms         0.04 ms      0.95 ms            5%       97.6 ms          <1%
coreml-gpu      581 ms   up to 0.78 ms      1.16 ms     up to 68%        8.2 ms    up to 10%
coreml-neural   657 ms   up to 0.15 ms      1.10 ms     up to 13%       23.1 ms          <1%

Tiny GPU jobs                    1 job     56 jobs
Metal alone, no Python         0.14 ms     0.21 ms
Through MLX                    0.14 ms     0.37 ms

MLX, 1 token: you predicted 20% overhead, measured 60%.

```

![For one token, over half of MLX's time is overhead, yet it still finishes first.](../diagrams/overhead.svg)

**Over half of MLX's time for one token isn't math.** It was between 53% and 61% in three runs. For 2,048 tokens it's only about 5%. The overhead hardly changes with the size of the job, so small jobs feel it most. That's one reason reading a prompt is so much more efficient than writing a reply, one token at a time.

**Most of the cost is the trip to the GPU, not MLX.** Sending one tiny job and waiting for it takes about 0.14 ms, even from bare Metal with no Python. MLX adds nothing we can measure to that. For a long list of jobs, it added between 0.06 and 0.16 ms in three runs. The two lists aren't identical, so treat that as rough.

**So batch your jobs.** Fifty-six jobs in one trip cost less than three times as much as one, not 56 times. It's also why [stopping after every step](../build/3-sharing-the-work.md) is so expensive: each stop is another round trip.

**Low overhead doesn't mean fast.** NumPy has the least overhead and is still far slower than MLX on real work. It runs on the CPU, where your program already is, so there's no trip to make. But then the CPU has to do all that math. Compare the *Total* columns to see which is faster, and the *Overhead* columns to see why. NumPy only wins when there's almost nothing to compute.

![Walking has no check-in, so it wins a short trip; the plane wins a long one, like the CPU and GPU.](../diagrams/trip.svg)

**Core ML pays up front.** It takes about half a second to convert and load the model before the first answer, against about 20 ms for MLX. After that, its cost per run is small on the CPU and Neural Engine. On the GPU we can only say it's under 0.8 ms.

**Core ML moves small jobs without telling you.** We asked for the GPU or Neural Engine, and it ran our smallest jobs on the CPU instead. Without checking, we'd have reported the CPU's overhead as the Neural Engine's. The "up to" figures come from the smallest jobs that really ran there. They include some math, so the true overhead is lower.

</details>

Two limits to keep in mind. "Getting ready" was measured once, and macOS saves some of that work, so your first run may be slower. And our `metal` version still uses MLX to send its jobs. For Metal with nothing on top, read [bare_metal.swift](bare_metal.swift).

## Step 4: your turn

[Build 1](../build/1-your-first-kernel.md) and [Build 2](../build/2-matrix-hardware.md) guide you from our slow kernel to one that keeps up with MLX. [Build 3](../build/3-sharing-the-work.md) splits the job between the GPU and the Neural Engine.

If you'd rather explore on your own first:

```bash
cp layers/step3_metal.py layers/step4_metal_tuned.py
```

Change the kernel's `name` too. The tests and the comparison find the new file by themselves. As a first target, get 2,048 tokens under 100 ms.

## Good to know

- **Metal without the setup.** `mx.fast.metal_kernel` compiles your code and manages memory and jobs for you. A standalone Metal app has to do all that itself, usually in Swift or C++.
- **Asking isn't getting.** Core ML treats your hardware choice as a request. `devices()` in step 5 reports where it plans to run, and the comparison prints it.
- **Core ML likes fixed sizes.** We build a separate model for 1 token and for 2,048. That is awkward for text, which grows one token at a time.
- **Core ML has extra copying.** Its input and output pass through NumPy on every run, so its 1-token times include some overhead that MLX avoids.

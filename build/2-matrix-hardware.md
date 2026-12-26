# Build 2: Matrix hardware

**You'll learn:** how to use the parts of the GPU made for matrices, and how to tell when you've reached the limit of the hardware.
**Time:** about an hour and a half. **You need:** your kernels from [Build 1](1-your-first-kernel.md).

We have 60 ms and MLX has about 6.4. Let's find out why.

## 1. Too much fetching

To make one output number, a thread reads a row of tokens and a row of weights. That's two reads for every multiply, and the next thread reads most of it all over again.

Now make a **block** of 32 by 32 outputs together. That needs 32 rows of each, but every number you read is used 32 times.

![Making a 32 by 32 block uses every number that is read 32 times.](../diagrams/blocks.svg)

Metal has instructions for exactly this. `simdgroup_half8x8` is an 8 by 8 matrix, held between the 32 threads of a SIMD group. One instruction multiplies two of them and adds the result to a third.

| Call | What it does |
|---|---|
| `simdgroup_load(m, pointer, row_length)` | Fetches an 8x8 tile from memory |
| `simdgroup_multiply_accumulate(d, a, b, c)` | `d = a × b + c` |
| `simdgroup_store(m, pointer, row_length)` | Writes a tile back |

Start with one 8x8 tile per SIMD group. Then make each group responsible for a bigger block.

<details>
<summary>Hint</summary>

- The weights must be flipped: `simdgroup_load(m, pointer, row_length, ulong2(0, 0), true)`.
- One threadgroup makes one block, so the grid is `(columns // 32 * 32, tokens // 32, 1)`, in groups of `(32, 1, 1)`.
- When the number of tokens doesn't divide evenly, the simplest fix is in Python: add rows of zeros with `mx.pad`, then cut them off the answer.
</details>

| Block | 2,048 tokens |
|---|---|
| 8 × 8 | 64 ms |
| 16 × 16 | 34 ms |
| **32 × 32** | **24.5 ms** |

## 2. The compiler can undo your work

When we tidied our 32x32 kernel to use short loops over the tiles, it went from 24 ms to **322**. Same math, same answers, 13 times slower.

The GPU's fastest memory is its **registers**, and they can't be looked up by a number that changes as the program runs. So when a loop says `left[n]`, the compiler may move all the tiles to slower memory. Writing the loop out in full fixes it, and you can ask the compiler to do that for you:

```cpp
#define UNROLL _Pragma("clang loop unroll(full)")

UNROLL for (int n = 0; n < 4; n++) { ... }
```

Put the `#define` in the kernel's `header`. That one hint is the whole difference. We can't see inside the compiler, so the reason is our best explanation, but the timing is certain.

## 3. Have we hit the wall?

24.5 ms is 14 times faster than where we began. MLX is still nearly four times ahead. Do we need a cleverer kernel?

Do the sum before you write any code. The job is 309 billion operations. In 6.4 ms, that's **48 trillion a second**, far more than our best kernel reaches, at 13 trillion. That gap is suspiciously large for the same hardware.

It *isn't* the same hardware. The M5's GPU has a **Neural Accelerator** in each core, made for multiplying matrices, and MLX uses it. We can test that by telling MLX it's on an older chip:

```bash
MLX_METAL_GPU_ARCH=applegpu_g16s uv run -m layers.compare --solutions --only mlx tiles --one tiles --many mlx
```

```text
                                 1 token                2,048 tokens   Answer  Core ML ran on
mlx                  0.64 ms (0.63-0.64)      21.81 ms (21.75-22.74)   ok      
tiles                0.65 ms (0.64-0.65)      24.59 ms (24.53-25.06)   ok      
```

**Without the accelerators, MLX takes 21.8 ms and we take 24.6.** We're within 13% of a kernel tuned by experts. No amount of polishing would have closed the rest.

This setting isn't documented, so use it for experiments only.

**Before you tune harder, check that you're using the same hardware as whatever you're chasing.**

## 4. Use the accelerators

The accelerators have no simple instruction of their own. You reach them through Apple's Metal Performance Primitives, by describing the job and letting Apple's code do it.

<details>
<summary>Hint</summary>

Add these to the `header`:

```cpp
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
```

Then, in the kernel:

1. Wrap each pointer as a `tensor`, giving its size with the *width first*.
2. Describe the job: `matmul2d_descriptor(64, 64, static_cast<int>(dynamic_extent), false, true)`. That's a 64x64 block of output, across the full width, with the second matrix flipped.
3. Take a `slice` of each tensor for this threadgroup's block, and call `run`.

Apple's instructions are in the comments at the top of a file on your Mac:

```bash
open -t /System/Library/Frameworks/MetalPerformancePrimitives.framework/Headers/MPPTensorOpsMatMul2d.h
```
</details>

The block size and number of SIMD groups matter here too:

| Block | SIMD groups | 2,048 tokens |
|---|---|---|
| 64 × 32 | 4 | 11.0 ms |
| 128 × 128 | 4 | 8.4 ms |
| 64 × 64 | 1 | 7.6 ms |
| **64 × 64** | **4** | **6.4 ms** |

And the full set:

```text
                                 1 token                2,048 tokens   Answer  Core ML ran on
mlx                  0.60 ms (0.60-0.60)         6.41 ms (6.41-6.66)   ok      
metal                2.58 ms (2.57-2.58)   338.49 ms (334.34-345.49)   ok      
four_at_once         1.23 ms (1.23-1.24)      59.47 ms (59.39-60.81)   ok      
one_token            0.61 ms (0.61-0.61)      59.87 ms (59.82-60.33)   ok      
tiles                0.61 ms (0.61-0.61)      24.95 ms (24.53-25.52)   ok      
accelerators         0.61 ms (0.61-0.61)         6.34 ms (6.33-6.38)   ok      
```

**Level with MLX.** The 1% between them isn't worth claiming, and MLX won some of our other runs. We came down from 340 ms, and it's less code than the tile version.

### Run the same kernel on an M3 Max

The same Metal matrix call also ran on an M3 Max. This command measures the six implementations on both prompt sizes.

```bash
uv run -m layers.compare --solutions --only mlx metal four_at_once one_token tiles accelerators --one mlx --many mlx
```

| M3 Max | 1 token | 2,048 tokens |
|---|---:|---:|
| MLX | 0.96 ms | 36.83 ms |
| Simple Metal | 3.81 ms | 984.03 ms |
| Tiled Metal | 0.97 ms | 41.14 ms |
| Metal matrix call | 0.97 ms | 35.81 ms |

These are medians for eight MLP steps. All six implementations passed the 1% relative-error check against FP32 NumPy. Tiling cuts the cost on the M3 Max too. The Metal matrix call and MLX finish within about 3% of each other on the long prompt. [Saved layer runs](../results/layers.jsonl)

## 5. Put it in the model

A test on random numbers isn't a language model. So take your best engine from [Tune 4](../tune/4-closing-the-gap.md), and change its `linear` to call your kernel.

Our engines use `bfloat16`, a different 16-bit format from `half`. Use a template so that one kernel handles both: write `T` in the source, and pass `template=[("T", x.dtype)]`.

**Predict:** how much faster will the whole model be?

```text
Clock (both jobs)                                 0.23 s                      0.23 s
Document: time to first token                     0.06 s                      0.06 s
Document: writing speed                         265.73 tok/s                262.60 tok/s
Chat: writing speed                             280.89 tok/s                285.30 tok/s
Peak memory                                       2.20 GB                     2.20 GB

Output:     PASS (lossy, text loss +0.01%)
Predicted:  1.00x
Measured:   1.00x  (runs overlap: too close to call)
```

No faster at all, and that's the *right* answer. We matched MLX's multiply, so swapping one for the other changes nothing. But now every multiply by the weights in that engine runs on GPU code you wrote yourself.

It's also a fair picture of this kind of work. Writing your own kernel only pays when it does something the library doesn't: an unusual number format, several steps joined into one, or a new chip that the library doesn't support yet.

On the M3 Max, the full BF16 engine took 0.588–0.589 s with the custom matrix call and 0.581–0.582 s with the built-in MLX path across two runs. The custom engine was about 1% slower and passed both quality checks. Its text loss was 0.06% above the FP32 starter baseline. The long-prompt MLP timing covers only part of the work the full engine does. [Saved full-engine runs](../results/runs.jsonl)

## Try it

1. **Join two steps.** `gate` and `up` read the same input. Make one kernel that produces both. Does reading the input once help?
2. **Check the rounding.** The tile kernel adds in 16-bit. Its error is about seven times MLX's, though still under our 1% limit. Can you add in 32-bit without losing the speed?

## Check yourself

<details>
<summary>Why does a bigger block help, and why not make it huge?</summary>

In a block of N by N, each number you fetch is used N times. But all those tiles have to fit in the registers. Once they don't, they spill into slower memory and you lose far more than you gained.
</details>

<details>
<summary>Your kernel is 4x slower than the library. What should you check first?</summary>

Whether the library is using hardware you aren't. Work out how many operations a second each one manages, and compare that with what the chip can do.
</details>

**Next:** [Build 3: Sharing the work](3-sharing-the-work.md)

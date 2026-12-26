# Build 1: Your first GPU kernel

**You'll learn:** how a GPU runs your code, and how to make a slow kernel several times faster with small changes.
**Time:** about an hour. **You need:** steps 1 to 3 of the [layers track](../layers/README.md). You don't need to know Metal. If you can read C, you can read this.

A **kernel** is a small program that thousands of GPU threads run at once. In the layers track, our simple one multiplied matrices correctly and 54 times slower than MLX. These lessons close that gap. You'll write the code; ours is in [solutions/kernels/](../solutions/README.md#kernels) if you get stuck.

## 1. Set up

```bash
cp layers/step3_metal.py layers/step4_metal_tuned.py
```

In the new file, change the kernel's `name` to `"metal_tuned"`. The tests and the comparison find the file by themselves:

```bash
uv run pytest tests/test_layers.py
uv run -m layers.compare --only mlx metal metal_tuned --one mlx --many mlx
```

Run both after every change. **A fast kernel with wrong answers is worth nothing**, and GPU mistakes rarely crash. They just give you wrong numbers.

## 2. How the GPU sees your code

Your source runs once per thread. Threads are organized like this:

| Name | What it is | In our kernel |
|---|---|---|
| Grid | All the threads | One for every output number |
| Threadgroup | Threads that run together and can share a little fast memory | 32 |
| SIMD group | Threads that move in step, running the same instruction together | 32 on the Mac we tested |

Each thread finds its own job from its position. In step 3, `thread_position_in_grid` says which output number to make.

So for 2,048 tokens and 3,072 outputs, that's 6.3 million threads, each reading two rows of 1,024 numbers.

![The grid holds every thread; a threadgroup is 32 of them; each makes one output number.](../diagrams/threads.svg)

## 3. Read four at a time

GPUs are built to handle numbers in groups of four. Our kernel fetches one, multiplies it, adds it, and goes back for the next.

Metal has a type for this, `half4`: four 16-bit numbers. Look at the same memory through it, and the loop runs a quarter as often.

**Predict:** how much faster will it be?

<details>
<summary>Hint</summary>

```cpp
const device half4* a = (const device half4*)(x + token * width);
```

`device` means ordinary GPU memory. Do the same for the weights, loop to `width / 4`, and add up in a `float4`. At the end, add its four parts: `total.x + total.y + total.z + total.w`.
</details>

Ours went from **336 ms to 93** on 2,048 tokens, or 3.6 times faster, and from 2.6 ms to 1.2 on one.

## 4. Change one line

Which threads work side by side is set by the `threadgroup` line in Python, not by the kernel. We tried five shapes and changed nothing else:

| Threadgroup (columns, tokens) | 2,048 tokens |
|---|---|
| (256, 1) | 100 ms |
| (32, 1) | 93 ms |
| (8, 1) | 92 ms |
| (32, 8) | 91 ms |
| **(8, 32)** | **60 ms** |

The last is a third faster, with the same math in the same number of threads. The likely reason is sharing. In a group 32 columns wide and one token tall, every thread wants a *different* row of weights. In a group 8 wide and 32 tall, many threads want the *same* row, so it's more likely to be close by already.

![In a wide group each thread needs its own row of weights; in a tall one, 32 threads share each row.](../diagrams/group_shapes.svg)

**On a GPU, deciding who works next to whom is part of the algorithm.**

## 5. One token is a different problem

That shape can't help with one token, because there's only one. Each output number is still made by a single thread, slowly working along 1,024 numbers.

So turn it round: have all 32 threads of a SIMD group share one row, each adding up its own part, then combine them. Metal does the last step in a single call, `simd_sum`.

<details>
<summary>Hint</summary>

- `thread_index_in_simdgroup` gives each thread a number from 0 to 31. Start your loop there and step by 32.
- `threadgroup_position_in_grid.x` says which block of output you're making.
- Have each SIMD group make 8 output numbers, so the input row is read once and used 8 times.
- The grid counts *threads*, so ask for `columns // 8 * 32`, in groups of `(32, 1, 1)`.
- `simd_sum` gives every thread the answer. Only thread 0 needs to write it.
</details>

Use this kernel for a few tokens and the earlier one for many. Here is where that gets us. The names are our solutions:

```text
                                 1 token                2,048 tokens   Answer  Core ML ran on
mlx                  0.60 ms (0.60-0.60)         6.41 ms (6.41-6.66)   ok      
metal                2.58 ms (2.57-2.58)   338.49 ms (334.34-345.49)   ok      
four_at_once         1.23 ms (1.23-1.24)      59.47 ms (59.39-60.81)   ok      
one_token            0.61 ms (0.61-0.61)      59.87 ms (59.82-60.33)   ok      
tiles                0.61 ms (0.61-0.61)      24.95 ms (24.53-25.52)   ok      
accelerators         0.61 ms (0.61-0.61)         6.34 ms (6.33-6.38)   ok      
```

**With one token, we've caught MLX.** We were four times slower. The job is now limited by reading weights from memory, and no cleverness gets around that.

With 2,048 tokens, we're still over nine times behind. That's next.

## Try it

1. **Break it on purpose.** Change `i += 32` to `i += 16`. Does it crash? What do the tests say?
2. **Find the crossover.** At how many tokens does the one-token kernel become the worse choice? We guessed 8 and never checked.

## Check yourself

<details>
<summary>Why add up in 32-bit when the inputs are 16-bit?</summary>

Adding a thousand 16-bit numbers rounds a thousand times, and the errors build up. In our test, adding in 16-bit gave more than three times the error and saved no time.
</details>

<details>
<summary>Your kernel passes with 1 token and fails with 7. Where would you look?</summary>

At how a thread works out its token, and at the edges. Seven doesn't divide evenly into most group sizes, so code that assumes full blocks goes wrong there.
</details>

**Next:** [Build 2: Matrix hardware](2-matrix-hardware.md)

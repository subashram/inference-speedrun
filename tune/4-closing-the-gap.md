# Tune 4: Closing the gap

**You'll learn:** what a mature engine does that ours doesn't, one change at a time.
**Time:** about an hour. **You need:** your engines from Tune [2](2-the-kv-cache.md) and [3](3-smaller-numbers.md).

mlx-lm runs the same model on the same chip, nearly twice as fast as our cached engine. Here we catch it.

We go back to the **32-bit** engine from Tune 2 for this. mlx-lm will use the same 32-bit weights, so it's a fair race, and the output can be checked word for word.

## 1. What's in the way?

```bash
uv run -m tune.where 002_kv_cache
```

```text
Writing one token, after a short prompt
  From one token to the next             12.1 ms, or 83 tokens per second
  Python describing the work              1.0 ms
  Separate operations in that work      4,187
```

The limit, 243 tokens per second, is 4.1 ms per token. We take 12. Where do the other 8 go?

The usual suspect is Python, but it takes 1 ms. The number that stands out is the last one: **4,187 operations** to write one word. For a single token, most are tiny. Many become separate jobs for the GPU, and starting a job costs time however little it does. It's like posting 4,000 letters with one word in each.

![Posting thousands of tiny letters takes far longer than sending the same words in fewer envelopes.](../diagrams/letters.svg)

So the plan is fewer, bigger jobs.

## 2. One kernel for attention

Our attention repeats the key and value heads, multiplies, adds a mask, applies softmax and multiplies again. MLX has one hand-tuned GPU program, or **kernel**, that does all of it:

```python
mx.fast.scaled_dot_product_attention(q, k, v, scale=..., mask="causal")
```

Copy your engine to `engines/005_fast_attention.py` and swap it in.

<details>
<summary>Hint</summary>

It expects a batch, so add a dimension with `q[None]` and remove it with `[0]`. The `scale` is `head_dim**-0.5`. It handles shared heads itself, so drop the `mx.repeat` lines. When there's only one new token, nothing needs hiding, so use `mask=None`.
</details>

```text
Clock (both jobs)                                   0.94 s                        0.74 s
Document: time to first token                       0.35 s                        0.23 s
Document: writing speed                            64.64 tok/s                   84.98 tok/s
Chat: writing speed                                88.02 tok/s                   97.04 tok/s
Peak memory                                         4.45 GB                       4.73 GB

Output:     PASS (same as baseline)
Predicted:  1.50x
Measured:   1.27x
```

A clear win, mostly for the long document. Chat hardly moved. We removed 504 of the 4,187 operations.

## 3. Then norm and rope

Which matter more, the big steps or the small ones? Each layer has four norms and two ropes, and every one is a handful of tiny operations. MLX has kernels for these too: `mx.fast.rms_norm` and `mx.fast.rope`.

Predict first. In [Tune 1](1-where-the-time-goes.md), norms and rope together were only 11% of the time spent *reading*.

<details>
<summary>Hint</summary>

```python
mx.fast.rms_norm(x, self.w[name + ".weight"], self.c["rms_norm_eps"])
mx.fast.rope(x[None], x.shape[-1], traditional=False, base=self.c["rope_theta"], scale=1.0, offset=start)[0]
```
</details>

```text
Clock (both jobs)                                       0.72 s                            0.57 s
Document: time to first token                           0.22 s                            0.21 s
Document: writing speed                                89.34 tok/s                      103.17 tok/s
Chat: writing speed                                    98.81 tok/s                      159.64 tok/s
Peak memory                                             4.73 GB                           4.19 GB

Output:     PASS (same as baseline)
Predicted:  1.10x
Measured:   1.26x
```

**Chat went from 99 to 160 tokens per second**, from replacing the "unimportant" parts. The operations fell from 3,683 to 1,321.

This is why we time reading and writing separately. When reading 2,000 tokens, each job is big and the cost of starting it disappears. When writing one token, starting jobs *is* the cost, so what matters is how many there are.

## 4. Never wait

Our loop asks for a token, waits for it, and only then describes the next one. While Python is writing out that description, the GPU sits idle.

It doesn't have to. MLX can describe the next step using a token it hasn't worked out yet. `mx.async_eval` starts the GPU and returns straight away, so by the time you read one token, the next is already under way.

![If Python describes the next step while the GPU works, the GPU never sits idle.](../diagrams/never_wait.svg)

<details>
<summary>Hint</summary>

Keep the token as an MLX array, and pass that array to `logits`. Only call `.item()` when you hand the token over:

```python
token = start(ids)
for i in range(n):
    following = start(token) if i < n - 1 else None
    yield token.item()
    token = following
```

Here `start` describes one step, calls `mx.async_eval` on the result, and returns it.
</details>

```text
Document: writing speed                               101.95 tok/s                       79.84 tok/s
Chat: writing speed                                   159.44 tok/s                      186.62 tok/s
```

```text
Predicted:  1.10x
Measured:   0.99x  (runs overlap: too close to call)
```

By our rules, that's **not a win**. Chat improved by 17%, but the document got slower, and overall nothing changed. We ran it twice, and neither run was a clear win.

We kept it anyway, because the chat gain is clear, and wrote down why. When a change helps one job and not the other, the question is what's special about the other. The document must have a different problem.

## 5. Room to grow

It does. Look at how the cache grows: for each new token, `mx.concatenate` makes a **new** array and copies all the old one into it. After a 2,090-token document, that's about half a gigabyte copied for every word.

So leave room. Make the array longer than you need, write each new token into the empty space, and make more only when it runs out.

![Growing the cache copies every old token each time; leaving room means only writing the new one.](../diagrams/room_to_grow.svg)

<details>
<summary>Hint</summary>

Save three things per layer: keys, values and how many positions are used. Add 256 extra positions at a time. Writing into part of an array looks like this:

```python
saved_k[:, start:end] = k
```

Then attend only to the used part, `saved_k[:, :end]`.
</details>

```text
Clock (both jobs)                                 0.58 s                      0.48 s
Document: time to first token                     0.21 s                      0.21 s
Document: writing speed                          84.98 tok/s                157.57 tok/s
Chat: writing speed                             186.61 tok/s                188.20 tok/s
Peak memory                                       4.19 GB                     4.39 GB

Output:     PASS (same as baseline)
Predicted:  1.10x
Measured:   1.21x
```

Writing about the document is nearly twice as fast, and chat didn't change. That's the mirror image of the last step.

## 6. The finish line

```bash
uv run bench.py 008_room_to_grow --against mlx_lm_reference --predict 1
```

```text
Clock (both jobs)                                 0.51 s                      0.49 s
Document: time to first token                     0.23 s                      0.22 s
Document: writing speed                         154.53 tok/s                157.59 tok/s
Chat: writing speed                             189.46 tok/s                184.65 tok/s
Peak memory                                       4.22 GB                     4.39 GB

Output:     PASS (same as baseline)
Predicted:  1.00x
Measured:   1.04x
```

**Level with mlx-lm, and slightly ahead on this test.** Be fair about that, though. Ours runs one model for one person, and uses slightly more memory. mlx-lm runs hundreds of models and serves many people at once. And the kernels doing the heavy lifting are the same ones, from MLX.

We now write at 188 tokens per second, 77% of the limit we worked out in Tune 1. There isn't much left to win with 32-bit weights.

## 7. Now shrink the weights

In [Tune 3](3-smaller-numbers.md), smaller weights barely helped writing. But now reading the weights really *is* the bottleneck. Predict what 16-bit does this time.

```text
Clock (both jobs)                                 0.48 s                      0.23 s
Document: time to first token                     0.21 s                      0.06 s
Document: writing speed                         159.36 tok/s                269.22 tok/s
Chat: writing speed                             187.46 tok/s                298.30 tok/s
Peak memory                                       4.39 GB                     2.20 GB

Output:     PASS (lossy, text loss +0.01%)
Predicted:  2.00x
Measured:   2.15x
```

There's the 2x we were promised. The same change gave chat nothing in Tune 3, and 59% now. **The order you fix things in decides what each fix appears to be worth.**

Then we tried 8-bit on top: 1.00x, no gain at all. The limit is now over 900 tokens per second and we're at about 300, so overhead is in charge again. That's how it goes: fix one bottleneck and you meet the next.

## The whole journey

![Eight steps take the benchmark from 6.77 to 0.23 seconds.](../diagrams/journey.svg)

| Step | Clock | What it fixed |
|---|---|---|
| Baseline | 6.77 s | |
| Score only the last position | 5.94 s | Wasted work |
| KV cache | 0.92 s | Repeated work |
| Fast attention | 0.74 s | Too many small jobs |
| Fast norm and rope | 0.57 s | Too many small jobs |
| Never wait | 0.58 s | An idle GPU |
| Room to grow | 0.48 s | Copying |
| 16-bit weights | 0.23 s | Reading from memory |

**30.8x faster**, measured directly against the baseline. The clocks for the middle steps come from separate runs, so they can differ by a few hundredths. Our code for each step is in [solutions/](../solutions/README.md).

## Try it

1. **Skip a step.** Take the final engine and remove only the fast norm and rope. Is it still worth as much as it was in section 3?
2. **Look at what's left.**
   ```bash
   uv run -m tune.where solutions/011_all_together
   ```
   Which part would you attack next, and what's the most you could gain?
3. **Go past the limit.** Speculative decoding guesses several tokens and checks them in one pass, so it reads the weights once for several words. It's on the [ideas list](../README.md#ideas-to-try).

## Check yourself

<details>
<summary>Why did fixing the norms help writing so much, when they took so little of the time when reading?</summary>

Starting a GPU job costs about the same however big it is. When reading, each job handles thousands of tokens and the cost is hidden. When writing one token, the jobs are tiny and the cost of starting them dominates.
</details>

<details>
<summary>You try an idea, it doesn't help, and you delete it. What might you have missed?</summary>

It may only be hidden behind a bigger problem, as 16-bit weights were. Write it in the log, and try it again when something bigger has been fixed.
</details>

<details>
<summary>How do you know when to stop?</summary>

Compare with the limit. At 77% of it, there's little left to win without changing the rules, such as using smaller weights or guessing ahead.
</details>

**Next:** [write your own GPU kernel](../build/1-your-first-kernel.md), or learn to [serve real people](../README.md#operate-serve-real-people).

# Tune 3: Smaller numbers

**You'll learn:** what 16-bit, 8-bit and 4-bit weights gain, what they cost, and why "smaller" isn't always faster.
**Time:** about 45 minutes. **You need:** your engine from [Tune 2](2-the-kv-cache.md).

Each weight in our engine is a 32-bit number. Half the size would mean half as much to read from memory, so the limit from [Tune 1](1-where-the-time-goes.md) doubles, from 243 tokens per second to 487.

Let's collect our free 2x.

## 1. One word

Qwen3's weights were published in a 16-bit format called **bfloat16**. The baseline *expands* them to 32-bit when it loads. So stop doing that:

```bash
cp engines/002_kv_cache.py engines/003_sixteen_bit.py
```

In `__init__`, change `mx.float32` to `mx.bfloat16`. Rounding will shift the answers slightly, so also set `LOSSY = True` at the top. The benchmark will then judge it on how well it predicts real text, instead of asking for identical words.

Predict the speedup, then measure:

```bash
uv run bench.py 003_sixteen_bit --against 002_kv_cache --predict 2
```

```text
Clock (both jobs)                                     0.92 s                          1.09 s
Document: time to first token                         0.33 s                          0.34 s
Document: writing speed                              67.42 tok/s                     51.06 tok/s
Chat: writing speed                                  88.99 tok/s                     70.30 tok/s
Peak memory                                           4.45 GB                         3.50 GB

Output:     PASS (lossy, text loss -0.00%)
Predicted:  2.00x
Measured:   0.84x
```

It got **slower**. The weights really are half the size, and the quality is the same. So what happened?

Stop here and think of two possible reasons before you go on.

## 2. Follow the numbers

This shows the kind of number going in and out of each part:

```bash
uv run -m tune.where 003_sixteen_bit --types
```

```text
Number types, the first time each part runs
  norm         bfloat16 in   bfloat16 out
  linear       bfloat16 in   bfloat16 out
  rope         bfloat16 in    float32 out
  attention    bfloat16 in    float32 out
  mlp           float32 in    float32 out
```

Look at `rope`. 16-bit goes in and 32-bit comes out. **When MLX combines the two, the result is 32-bit.** The angles in `rope` are still 32-bit, so everything after them is too.

That's the worst of both worlds: 32-bit arithmetic, plus converting every 16-bit weight on the way in.

![One 32-bit input to rope turns everything after it into 32-bit.](../diagrams/spreading_types.svg)

## 3. Fix it

Find every place that creates a 32-bit number and make it match `x`. There are two.

<details>
<summary>Hint</summary>

The angles in `rope`:

```python
cos, sin = mx.cos(angles).astype(x.dtype), mx.sin(angles).astype(x.dtype)
```

And the mask in `attention`, which `mx.full` makes 32-bit unless told otherwise:

```python
mx.full((length, start + length), -mx.inf, dtype=x.dtype)
```

Work out the angles in 32-bit *first*, then convert. Doing it all in 16-bit would blur the positions in long prompts.
</details>

Check with `--types` that nothing says `float32` any more, then measure again:

```text
Clock (both jobs)                                0.91 s                     0.65 s
Document: time to first token                    0.33 s                     0.12 s
Document: writing speed                         67.78 tok/s                85.10 tok/s
Chat: writing speed                             89.88 tok/s                91.18 tok/s
Peak memory                                      4.45 GB                    2.23 GB

Output:     PASS (lossy, text loss +0.24%)
Predicted:  2.00x
Measured:   1.40x
```

**From 0.84x to 1.40x by changing two lines.** Reading got about 2.7x faster and memory halved.

But look at chat: 90 tokens per second before, 91 now. The limit doubled and the speed didn't move. Something else must be holding it back. Keep that in mind.

## 4. Go smaller

With 8 or 4 bits, a number can only take 256 or 16 values. That's too few to cover every weight, so the weights are split into groups of 64. Each group stores its own scale and starting point, and every weight becomes a step on that small ruler. This is **quantization**.

![Fewer bits means fewer marks on the ruler, so each weight moves further to reach one.](../diagrams/rulers.svg)

MLX does the hard part with three functions:

| Function | What it does |
|---|---|
| `mx.quantize(w, group_size=64, bits=8)` | Shrinks a table into three arrays: steps, scales and starting points |
| `mx.quantized_matmul(x, *parts, transpose=True, group_size=64, bits=8)` | Multiplies by it directly |
| `mx.dequantize(*parts, group_size=64, bits=8)` | Expands it again |

Copy your fixed engine to `engines/004_eight_bit.py` and try it. You need to change `__init__`, `linear` and the embedding lookup in `logits`.

<details>
<summary>Hint</summary>

Only shrink the big tables, which have two dimensions. The norms are tiny and sensitive, so leave them.

In `logits`, pick the rows you need from all three arrays, and *then* expand them:

```python
rows = [part[mx.array(ids)] for part in self.w["model.embed_tokens.weight"]]
x = mx.dequantize(*rows, group_size=64, bits=8)
```
</details>

Then change `8` to `4` in another copy. Ours, against the 16-bit engine:

| Weights | Size | Speed | Text loss | Verdict |
|---|---|---|---|---|
| 16-bit | 1.19 GB | | +0.24% | Pass |
| 8-bit | 0.63 GB | 1.02x, too close to call | +0.39% | Pass |
| 4-bit | 0.34 GB | 1.04x | **+5.82%** | **Fail** |

**Text loss** is how surprised the model is by ordinary writing. We allow a rise of 1%. By that rule 4-bit fails here, though larger models usually cope with it better. They have more weights to share the damage.

Numbers only tell you so much, so read what each one writes:

```bash
uv run run.py solutions/005_four_bit "Explain in two sentences how a bicycle stays upright."
```

## 5. The puzzle that's left

The weights are now about a quarter of their original size at 8-bit, and a seventh at 4-bit. The limit has gone from 243 to over 900 tokens per second. And we're still writing at about 95.

So we've been fixing the wrong thing. Reading weights from memory **is** a limit, but it isn't *our* limit yet. Until the real one is gone, smaller weights buy memory and faster reading, but hardly any writing speed.

What's really in the way? That's the last lesson.

Our versions are in [solutions/](../solutions/README.md), numbers 003 to 006.

## Try it

1. **Shrink only part of the model.** Keep the embedding table at 16-bit and everything else at 4-bit. Does the quality pass? What does that tell you about the table?
2. **Change the group size** from 64 to 32 with 4-bit weights. Predict what happens to the size and the loss.

## Check yourself

<details>
<summary>Did either exercise rescue 4-bit?</summary>

No. Keeping the embedding table at 16-bit cut the loss from 5.82% to 4.80%, and groups of 32 cut it to 4.64%. Both help and neither gets near 1%. The damage is spread across the whole model, not hiding in one table.
</details>

<details>
<summary>How could you have caught the 32-bit mistake without a benchmark?</summary>

Print the types. A single 32-bit array anywhere in the chain spreads to everything after it, without any warning.
</details>

<details>
<summary>A model is advertised as "4-bit, 4x faster than 16-bit". When could that be true?</summary>

When reading weights is what holds it back: a big model, on an engine with little overhead. For a small model or a slow engine, expect much less.
</details>

<details>
<summary>Why judge on real text instead of checking for identical words?</summary>

Rounding makes tiny changes. When two words are nearly tied, a tiny change can swap them, and the text then takes a different path that may be just as good. Loss measures quality without demanding the same words.
</details>

**Next:** [Tune 4: Closing the gap](4-closing-the-gap.md)

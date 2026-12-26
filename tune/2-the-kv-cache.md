# Tune 2: The KV cache

**You'll learn:** to build the most important speedup in LLM inference.
**Time:** about an hour. **You need:** [Tune 1](1-where-the-time-goes.md), and an editor.

## 1. The waste

Remember this from [lesson 1](../lessons/1-next-word.md)?

```
read  5 tokens, wrote ' Paris'
read  6 tokens, wrote '.'
read  7 tokens, wrote ' The'
```

To write each word, the engine reads everything again. With a 2,090-token document, it processes 2,090 tokens to produce one, then 2,091 to produce the next.

But what changes for the old tokens? **Nothing.** A token can only look *back*, so adding a word at the end can't affect the ones before it. We work out the same numbers every time and throw them away.

![Without a cache you reread the whole book to write each word; a bookmark and notes let you carry on.](../diagrams/reading_again.svg)

## 2. What to keep

When a new token looks back, it needs just two things from each earlier token, in each layer:

- its **key**, which says what it has to offer
- its **value**, which is what it passes on

So keep those. That's the **KV cache**. A new token works out its own query, key and value, adds the key and value to the pile, and looks back over the pile.

Nothing else from the past is needed. Not the queries, the MLP results or the scores.

![Without a cache every token is read again for each new word; with one, only the newest is.](../diagrams/kv_cache.svg)

## 3. Predict

The clock was 5.99 seconds: about 5.7 for writing and 0.3 for reading the document the first time. If every token after the first became nearly free, what would the clock be? Write down your guess as a speedup.

Then answer a harder one: **will the first word come any sooner?**

## 4. Build it

Copy the current record and edit your copy:

```bash
cp engines/001_last_logits.py engines/002_kv_cache.py
```

There are four changes. Try each one from its description before you open the hint.

**Change 1: keep the keys and values.** Give `attention` a dictionary called `cache`. After working out `k` and `v`, join them to the saved ones for this layer, and save the result.

<details>
<summary>Hint</summary>

Do it after `rope` and before `mx.repeat`. The shapes are (heads, length, head_dim), so join along axis 1:

```python
if name in cache:
    k = mx.concatenate([cache[name][0], k], axis=1)
    v = mx.concatenate([cache[name][1], v], axis=1)
cache[name] = (k, v)
```
</details>

**Change 2: number the positions correctly.** A new token arrives alone, so `rope` thinks it's at position 0. It needs to know how many came before.

<details>
<summary>Hint</summary>

Before you add to the cache, the number already seen is `cache[name][0].shape[1]`, or 0 if it's empty. Call it `start`, pass it to `rope`, and count from there:

```python
angles = mx.arange(start, start + length, dtype=mx.float32)[:, None] * freqs
```
</details>

**Change 3: fix the "no peeking" mask.** It's a square of `length` by `length`. Now there are `length` new tokens looking at `start + length` keys.

<details>
<summary>Hint</summary>

The first new token may see everything up to itself, which is `start + 1` keys:

```python
future = mx.triu(mx.full((length, start + length), -mx.inf), k=start + 1)
```
</details>

**Change 4: feed in only the new token.** In `generate`, start with an empty cache. Pass the whole prompt the first time, and after that just the token you wrote.

<details>
<summary>Hint</summary>

```python
cache = {}
for _ in range(n):
    token = mx.argmax(self.logits(ids, last_only=True, cache=cache)[-1]).item()
    ids = [token]
    yield token
```

`logits` also needs to pass `cache` down to `attention`. When it's called without one, use a new empty dictionary.
</details>

## 5. Is it right?

Let the tests decide, not your eyes:

```bash
uv run pytest tests/test_engines.py -k 002
```

We broke ours in three ways to see what each looks like. We asked how a bicycle stays upright:

| Mistake | What it wrote | Caught by |
|---|---|---|
| Every new token thinks it's at position 0 (change 2) | "...the road, the road, the road, it, it is a the road..." | The first test |
| Old mask, so new tokens can't see most of the past (change 3) | "AQuestionQuestionQuestionQuestion..." | The first test |
| Cache kept on `self` and never emptied (change 4) | A perfect answer | Only the second test |

The last is the dangerous one. The first answer is perfect. The *next* prompt then gets mixed up with the one before it. On a real server, that could mean one person's text affecting another's answer.

## 6. Is it fast?

```bash
uv run bench.py 002_kv_cache --against 001_last_logits --predict YOUR_GUESS
```

Ours:

```text
Clock (both jobs)                             5.99 s                  0.92 s
Document: time to first token                 0.33 s                  0.33 s
Document: writing speed                       2.95 tok/s             66.91 tok/s
Chat: writing speed                          56.25 tok/s             89.80 tok/s
Peak memory                                   4.02 GB                 4.45 GB
```

**6.5x faster overall, and 23x faster at writing about the document.** Record yours in the [log](../LOG.md).

Now look at the line that didn't move. The first word still takes 0.33 seconds, because the prompt has to be read once whatever happens. The cache speeds up *writing*. Reading needs different tricks.

## 7. What it costs

Peak memory went up by 0.43 GB. You can work out why:

> 28 layers × 2 (key and value) × 8 heads × 128 numbers × 4 bytes = 229 KB per token

For 2,106 tokens that's 0.48 GB, close to what we measured. This is the trade at the center of LLM serving: **memory for speed.** With many users it becomes the main thing you run out of, as [Operate 3](../operate/3-running-out-of-memory.md) shows.

If you're stuck, or want to compare, our version is [solutions/002_kv_cache.py](../solutions/002_kv_cache.py).

## Try it

1. **Watch the advantage grow.** Without a cache, does the 100th token take longer than the 10th? With one? Chat with both engines and watch:
   ```bash
   uv run run.py 001_last_logits "Tell me a long story about a lighthouse." -n 200
   uv run run.py 002_kv_cache "Tell me a long story about a lighthouse." -n 200
   ```
2. **Look for the next problem.** What dominates now, and how far is writing from the limit of 243 tokens per second?
   ```bash
   uv run -m tune.where 002_kv_cache
   ```

## Check yourself

<details>
<summary>Why can we keep keys and values, but not the final scores?</summary>

We could keep the old scores, but nothing would ever use them. The only things a new token needs from earlier ones are their keys and values.
</details>

<details>
<summary>Would this work if tokens could also look forward?</summary>

No. A new token would then change every earlier one, and nothing saved would still be true. The "no peeking" rule is what makes the cache possible.
</details>

<details>
<summary>Someone edits a word at the start of a long chat. What can the cache reuse?</summary>

Only what came before the edit. Everything after it looked back at the old word, so it has to be read again.
</details>

**Next:** [Tune 3: Smaller numbers](3-smaller-numbers.md)

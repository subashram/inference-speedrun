# Tune 1: Where the time goes

**You'll learn:** how to find what's slow, how fast your Mac could possibly go, and how to predict a speedup before you build it.
**Time:** about 25 minutes. **You need:** the Qwen3 weights ([set up](../README.md#set-up)) and lessons [1](../lessons/1-next-word.md) and [2](../lessons/2-inside-a-layer.md).

Most failed optimizations are good work on the wrong thing. So in this lesson we don't make anything faster. We find out what's worth trying.

## 1. Two different jobs

An engine **reads** your prompt, then **writes** the answer one token at a time. The benchmark times both: a short chat, and a question about a 2,090-token document.

On an M5 Max the baseline takes 6.8 seconds for the two. mlx-lm takes about half a second with the same weights. By the end of these four lessons, you'll have caught it.

## 2. How fast could it go?

To write one token, the chip has to read every weight from memory. However good the code is, that takes time. So there's a limit:

> best writing speed = memory speed ÷ size of the weights

![Every weight must pass through memory's doorway for each word, so smaller weights get through sooner.](../diagrams/doorway.svg)

```bash
uv run ceiling.py
```

```text
Measured GPU read bandwidth: 580 GB/s
Qwen3-0.6B weights:          596 million

Format        Size      Best case
32-bit     2.38 GB      243 tok/s
16-bit     1.19 GB      487 tok/s
8-bit      0.63 GB      916 tok/s
4-bit      0.34 GB     1731 tok/s
```

The baseline uses 32-bit weights, so its limit here is 243 tokens per second. It writes at about 50 in a short chat, and under 3 with the document. **It isn't close to the limit, so memory speed isn't its problem yet.** Buying a faster Mac would be the wrong fix.

## 3. Where does the time go?

```bash
uv run -m tune.where 000_baseline
```

```text
Reading 2,048 tokens, by part
  Comparing tokens (rest of attention)    38%
  Weight tables in the layers             38%
  Scoring the vocabulary                  10%
  Norms                                    7%
  Position (rope)                          4%
  Rest of the MLP                          3%
```

"Weight tables" is every multiplication by learned weights inside the layers. "Comparing tokens" is attention: each token looking at every earlier one.

The tool makes each part finish before the next begins. Normally MLX is lazy, saves up the work and does it all at the end, so a simple timer would blame whichever line happened to come last. Stopping like this adds some time of its own, so trust the shares more than the exact numbers.

## 4. From a share to a prediction

If a part takes 10% of the time and you remove it completely, 90% is left:

> speedup = 1 ÷ (1 − share) = 1 ÷ 0.90 = **1.11x**

This is known as **Amdahl's law**, and it's sobering. Even a perfect fix to something small gains little.

![Removing a part that takes 10% of the time gives 1.11x; removing half gives 2x.](../diagrams/amdahl.svg)

Let's test it. The baseline scores the whole vocabulary at every position, when it only needs the last one. Attempt 001 fixes that. See what changed:

```bash
diff engines/000_baseline.py engines/001_last_logits.py
```

Then measure it, which takes about a minute. The benchmark won't start until you've made a prediction:

```bash
uv run bench.py 001_last_logits --against 000_baseline --predict 1.11
```

```text
Clock (both jobs)                       6.77 s            5.94 s
Document: time to first token           0.37 s            0.33 s
Document: writing speed                 2.58 tok/s        2.97 tok/s
Chat: writing speed                    54.70 tok/s       56.72 tok/s
Peak memory                             4.82 GB           4.02 GB
```

That's 1.14x, close to the 1.11x we worked out. Before we had this breakdown, we guessed 1.35x from the *size* of the vocabulary table. The [log](../LOG.md) explains what was wrong with that guess.

## 5. The clue in the table

Compare the two writing speeds: 56 tokens per second in the chat, and 3 with the document. It's the same engine doing the same job, writing one token.

The only difference is how much came before. Hold on to that, because it's the whole of the next lesson.

## Try it

Guess before you run each one.

1. **Predict the best case.** If you could make "Comparing tokens" free, how much faster would reading be? Use the formula.
2. **Compare the two engines.** Which line should nearly disappear?
   ```bash
   uv run -m tune.where 001_last_logits
   ```
3. **Find your Mac's limit** with `ceiling.py`, and work out what fraction of it the baseline reaches in a chat.

## Check yourself

<details>
<summary>In exercise 1, what's the answer?</summary>

1 ÷ (1 − 0.38) = 1.6x. That's worth having, but it's the most you could get, however clever the code.
</details>

<details>
<summary>A friend made one function 100 times faster, and the program is only 3% faster. What happened?</summary>

The function took about 3% of the time. Making it 100 times faster is nearly the same as removing it.
</details>

<details>
<summary>Is the memory limit the same for reading a prompt?</summary>

No. When reading, thousands of tokens share a single pass over the weights, so memory is rarely the problem. Arithmetic is.
</details>

**Next:** [Tune 2: The KV cache](2-the-kv-cache.md)

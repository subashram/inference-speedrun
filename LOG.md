# Attempt log

`bench.py` prints a row to paste here. Fill in the last two columns yourself.

**Speedup** is against the engine in the second column. **Clock** is the total time for both jobs.

| Attempt | Against | Mac | Weights | Predicted | Measured | Clock | Output | Keep? | Why |
|---|---|---|---|---|---|---|---|---|---|
| 000_baseline | | Apple M5 Max | random | | | 6.83 s | | | Starting point |
| 001_last_logits | 000_baseline | Apple M5 Max | random | 1.35x | 1.15x | 5.95 s | PASS | Yes | [Notes](#last-logits-notes) |
| 001_last_logits | 000_baseline | Apple M5 Max | real | 1.35x | 1.14x | 5.94 s | PASS | Yes | Same as with random weights |

**Target:** mlx-lm with the same 32-bit weights takes 0.50 s, 12x faster than 001.

<a id="last-logits-notes"></a>

## 001_last_logits

**Change:** when generating, score the vocabulary for the last position only. The baseline scores every position and throws the rest away.

**Prediction: 1.35x.** The vocabulary table holds 26% of the model's weights (156 of 596 million). Skipping nearly all of that work should leave 74%, and 1 / 0.74 = 1.35.

**Result: 1.15x.** A real gain, but less than half of what was predicted.

**Why the guess was wrong:** it assumed time is proportional to weights. Timing each part of one pass over 2,048 tokens gave:

| Part | Time | Share |
|---|---|---|
| Scoring the vocabulary | 55 ms | 14% |
| Comparing tokens with each other (attention scores, softmax, mixing) | 168 ms | 42% |
| Everything else | 177 ms | 44% |

Comparing every token with every other token uses no weights at all, so counting weights missed it completely. Removing 14% predicts 1 / 0.86 = 1.16x, which matches.

**Next:** that comparison is redone from scratch for every new token. What if we kept the results?

<!-- Copy this for each attempt:

## 00X_name

**Change:**

**Prediction: ?x.** Because...

**Result: ?x.**

**Why:**

**Next:**
-->

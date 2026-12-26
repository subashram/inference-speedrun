# Operate 1: What "slow" feels like

**You'll learn:** the two waits every user notices, what causes each, and how to set a target for them.
**Time:** about 20 minutes. **You need:** the Qwen3 weights ([set up](../README.md#set-up)) and lessons [1](../lessons/1-next-word.md) and [2](../lessons/2-inside-a-layer.md).

"It's slow" can mean two different things, and they have different fixes. So before you tune a server, find out which one you have.

## 1. Two waits

- **First word:** the silence between pressing Enter and seeing anything. The model is reading the prompt.
- **Writing speed:** how fast words appear after that, in tokens per second.

You'll also see these called *time to first token* (TTFT) and *inter-token latency*, which is the gap between tokens.

![The first wait is silence while the prompt is read; the second is the gap between words.](../diagrams/two_waits.svg)

## 2. Measure them

Start a server in one terminal:

```bash
uv run -m operate.serve
```

It runs mlx-lm's server, which only this Mac can reach. In a second terminal, pretend to be one person sending short questions:

```bash
uv run -m operate.load chat --users 1 --rounds 6
```

```text
         first word (s)     tokens/s each     tokens/s   met
 users   typical  worst    typical  worst    together   target
     1      0.05   0.05        139    134         137   6/6
```

Those are from an M5 Max, and yours will differ. **Typical** is the middle result. **Worst** is the unluckiest request. Look at both, because an average hides the person who had a bad time.

Now send documents of about 4,000 tokens instead. Which of the two waits will change? Guess first.

```bash
uv run -m operate.load document --users 1 --rounds 6
```

```text
         first word (s)     tokens/s each     tokens/s   met
 users   typical  worst    typical  worst    together   target
     1      0.20   0.21        182    176         141   6/6
```

The first word took four times as long. Writing didn't slow down.

## 3. Why reading and writing differ

The prompt was 100 times longer, but the wait was only 4 times longer. The model reads a prompt in big batches, thousands of tokens at once. It writes one token at a time, because each depends on the one before.

Here that meant reading at roughly 25,000 tokens per second and writing at under 200. So:

| People say | Usually means | Look at |
|---|---|---|
| "Nothing happens for ages" | Slow first word | Long prompts, or waiting behind other people |
| "It types slowly" | Slow writing | Model size, or many people writing at once |

This model is tiny. A larger model or an older Mac stretches both waits, and a long prompt can then mean many seconds of silence.

## 4. Don't trust small differences

Did writing get *faster* with documents, 182 against 139? No. Similar requests on this Mac ranged from 115 to 204 tokens per second.

With one user, the GPU has a tiny rest between tokens, and its speed wanders. When we kept it constantly busy, the speed barely moved. So run a test twice before you believe it, and be extra careful with one or two users.

## 5. Choose a target

How slow is too slow? Try it. This plays back text at any speed, with no model involved:

```bash
uv run -m operate.feel --first 2 --speed 15
```

Change the numbers until it annoys you, then stop just before that. Write it down as one sentence:

> The first word arrives within **2 seconds**, then at least **15 tokens per second**.

That's the default target in this course, and `met` counts the requests that achieved it. It's a starting point, not a standard. Someone chatting may be happy at reading speed. A coding agent, which writes far more than anyone reads, needs a much higher second number.

Use your own with `--first` and `--speed`.

## Try it

Guess before you run each one.

1. **Find your own limits.** Is a slow first word worse than slow writing?
   ```bash
   uv run -m operate.feel --first 6 --speed 40
   uv run -m operate.feel --first 0.3 --speed 5
   ```
2. **Solve a puzzle.** These prompts are about 2,000 tokens long. How long will the first word take? Read the last lines of the output to see why.
   ```bash
   uv run -m operate.load agent --users 1 --rounds 6
   ```

## From Tune to serving

Use the [Tune profiler](../tune/1-where-the-time-goes.md) to predict which wait a server user will notice when the prompt gets longer.

1. Run `uv run -m tune.where solutions/011_all_together`. Note the biggest share under **Reading 2,048 tokens** and the time **From one token to the next**. Predict which server metric will move more as the prompt grows, first-token latency or writing speed.
2. With the same local server running, test one user with each workload. Run both commands twice.
   ```bash
   uv run -m operate.load chat --users 1 --rounds 6
   uv run -m operate.load document --users 1 --rounds 6
   ```
3. Compare the typical first-word time and typical tokens per second per user across the two runs. Check how many prompt tokens the server remembered. Explain which wait changed consistently, and name one change from Tune you would investigate for that wait.

Tune profiles the course engine in-process. Operate measures requests to an `mlx-lm` server. Use the profile to predict the direction of the change. The server timings also reflect request handling and how many prompt tokens the server could reuse.

## Check yourself

<details>
<summary>Users complain that a long report takes ages to start being summarized. Would a server that writes twice as fast help?</summary>

Hardly. They're waiting for the model to read. Faster reading, a shorter prompt, or not reading the same text twice would help.
</details>

<details>
<summary>A server's average first word is 0.5 seconds. Is that good?</summary>

You can't tell. Nine people could wait 0.1 seconds while the tenth waits 4. Ask for the worst case too.
</details>

<details>
<summary>In the puzzle, why was a 2,000-token prompt almost as quick as a 40-token one?</summary>

Every request starts with the same long instructions. The server remembered its work on them and only read the new part. That's a big win for agents, and a later lesson covers it.
</details>

**Next:** [Operate 2: More than one user](2-more-than-one-user.md)

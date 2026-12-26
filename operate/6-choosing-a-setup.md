# Operate 6: Choosing a setup

**You'll learn:** how to compare two setups fairly, using quality as well as speed.
**Time:** about 40 minutes, plus a download. **You need:** [Operate 5](5-dont-read-it-twice.md), [Ollama](https://ollama.com), and a second model. We use gpt-oss:20b, a 13.8 GB download that suits a Mac with 32 GB or more. Any model will do.

So far we've tuned a tiny model, because it's quick to learn on. Now for a real decision: would you give people *this*, or something better and slower?

A **setup** is a model, an engine and its settings. People use all three together, so that's what we'll compare.

## 1. Quality first

A fast wrong answer isn't worth much. This asks 20 questions with known answers:

```bash
uv run -m operate.serve --copy-saved --spare 4
```

```bash
uv run -m operate.quality
```

```text
facts         3/5
reasoning     3/5
reading       5/5
instructions  3/5
Total         14/20
```

It also prints what went wrong. Our small model said the capital of Australia is "Australia". But it got every question about a message it was given, so it isn't useless. It may suit sorting emails better than answering questions.

Now the larger one. Stop the first server. Quit the Ollama app if it's open, then start Ollama in a terminal:

```bash
ollama serve
```

```bash
ollama pull gpt-oss:20b
```

```bash
uv run -m operate.quality --url http://127.0.0.1:11434 --model gpt-oss:20b
```

```text
facts         5/5
reasoning     5/5
reading       5/5
instructions  5/5
Total         20/20
```

Twenty questions can show a big gap like this one. They can't separate two good models. For a real decision, **write your own 20 from the work people will actually do.** They're in a plain list in [quality.py](quality.py).

## 2. Then capacity

Same test, same target as before:

```bash
uv run -m operate.load chat --users 1 2 4 --url http://127.0.0.1:11434 --model gpt-oss:20b
```

```text
         first word (s)     tokens/s each     tokens/s   met
 users   typical  worst    typical  worst    together   target
     1      0.11   0.11        114    112         104   2/2
     2      1.43   1.58        114    112         100   4/4
     4      3.73   4.10        115    115         109   0/8

Most users with everyone inside the target (first word within 2 s, then 15 tokens/s): 2
```

Look at the shape before you blame the model. Speed each stays the same, the total never grows, and the first word gets later and later. You've seen this in [Operate 2](2-more-than-one-user.md): **it's a queue.** Our Ollama, version 0.33, served one person at a time unless told otherwise.

Stop it, and allow more:

```bash
OLLAMA_NUM_PARALLEL=16 ollama serve
```

```bash
uv run -m operate.load chat --users 1 4 8 12 16 --url http://127.0.0.1:11434 --model gpt-oss:20b
```

```text
         first word (s)     tokens/s each     tokens/s   met
 users   typical  worst    typical  worst    together   target
     1      0.11   0.11        115    114         104   2/2
     4      0.19   0.20         54     51         200   8/8
     8      0.28   0.35         28     27         211   16/16
    12      0.42   0.47         19     18         215   24/24
    16      0.55   0.66         15     14         222   3/32

Most users with everyone inside the target (first word within 2 s, then 15 tokens/s): 12
```

From 2 people to 12. This time the limit is real: from 4 users on, the total is stuck near 200 to 220 tokens per second, and everyone just gets a thinner slice.

## 3. Check what the target is hiding

There's one more line in that output:

```text
This model thinks first. People saw thinking, not an answer, for the first 8.5 s
```

gpt-oss writes notes to itself before it answers. Our tool starts the "first word" clock at those notes. With 16 users, the *answer* took over 8 seconds to begin, though the table says 0.55.

![With 16 users the first word came after 0.55 seconds, but it was thinking; the answer took 8.5.](../diagrams/thinking.svg)

If your app shows the thinking, that may be fine. If it hides it, people are staring at nothing, and your target is measuring the wrong thing. Ask for less thinking, or count only the answer.

## 4. Decide, and write down why

| | Qwen3-0.6B, mlx-lm | gpt-oss:20b, Ollama |
|---|---|---|
| Quality | 14 of 20 | 20 of 20 |
| Users inside the target | 32 | 12 |
| Settings that mattered | Batching (on already) | `OLLAMA_NUM_PARALLEL` |
| Before the answer starts | Under a second | Longer, as it thinks first |
| Good for | Simple, high-volume jobs on text you provide | Questions and reasoning for a small team |

For a team of 10 asking real questions, we'd pick the second without hesitating. **It's slower by every measure in this course, and it's the right choice.**

This does **not** show that one engine is faster than the other, because the models differ. To compare engines, keep the model, its precision and the prompts the same, and change only the engine. We tried to load our small model into Ollama for exactly that, but this version couldn't convert it.

## Try it

1. **Write five questions of your own** in [quality.py](quality.py), from work you know well. Does your ranking change?
2. **Send documents to the larger model.** Guess its number first.
   ```bash
   uv run -m operate.load document --users 1 2 4 8 --url http://127.0.0.1:11434 --model gpt-oss:20b
   ```
3. **Check its memory** while it's loaded. Our load tester can't see inside Ollama, so ask Ollama:
   ```bash
   ollama ps
   ```

## Check yourself

<details>
<summary>A benchmark says engine A is twice as fast as engine B. What do you ask first?</summary>

Was it the same model at the same precision, with the same prompts and the same number of users? And were both set up properly, or left on their defaults? Our Ollama's default served 2 people, and one setting made it 12.
</details>

<details>
<summary>How can you tell a queue from a full chip?</summary>

In a queue, people who are being served go at full speed, and the first word gets later. On a full chip, the first word stays quick and everyone's writing slows down together.
</details>

<details>
<summary>Two models score 18 and 19 out of 20. Which is better?</summary>

You can't say. One question could be luck. Ask more questions, or choose on speed and memory instead.
</details>

**Next:** [Operate 7: Keeping it running](7-keeping-it-running.md)

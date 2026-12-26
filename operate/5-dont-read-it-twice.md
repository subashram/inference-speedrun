# Operate 5: Don't read it twice

**You'll learn:** how servers reuse earlier work, how much it saves, and what happens when there isn't enough room.
**Time:** about 25 minutes. **You need:** [Operate 4](4-the-long-prompt-problem.md).

Chat models have no memory between messages. Each time you ask a follow-up, the app sends the *whole conversation* again. So does a coding agent, with thousands of tokens of instructions, at every step.

A server that keeps its notes from last time only has to read the new part. This is called **prompt caching** or **prefix caching**.

## 1. People who come back

In this test, 16 people each have their own 4,000-token document. They ask a question, spend about 4 seconds reading the answer, then ask another. How many of those documents need to be read again?

```bash
uv run -m operate.serve --copy-saved --spare 4
```

```bash
uv run -m operate.load followup --users 16 --think 4
```

```text
         first word (s)     tokens/s each     tokens/s   met
 users   typical  worst    typical  worst    together   target
    16      4.80   6.51         25     11         209   2/32

Most users with everyone inside the target (first word within 2 s, then 15 tokens/s): 0
Typical prompt: 4,060 tokens, 4 of them remembered from before
New tokens to read, on average: 3,426
```

Hardly anything was reused, and only 2 of 32 requests met the target. Why? The server has caching switched on.

## 2. Not enough room

It saves 10 conversations, and there are 16 people. While you're reading your answer, others finish theirs, and your notes are thrown out to make room. By the time you ask again, they're gone. Then reading your document again pushes out somebody else's.

![A shelf with 10 places cannot hold notes for 16 people, so yours are gone when you come back.](../diagrams/small_shelf.svg)

Give it space for everyone:

```bash
uv run -m operate.serve --copy-saved --spare 4 --prompt-cache-size 40
```

```text
         first word (s)     tokens/s each     tokens/s   met
 users   typical  worst    typical  worst    together   target
    16      0.48   1.07         39     32         603   32/32

Everyone was inside the target (first word within 2 s, then 15 tokens/s) at every step. Try more than 16.
Typical prompt: 4,060 tokens, 4,039 of them remembered from before
New tokens to read, on average: 21
```

**The first word came 10 times sooner, from changing one number.** Writing got faster too, because the GPU was no longer busy re-reading.

## 3. A cache that's too small is barely a cache

We also switched saving off completely, and ran everything twice:

| Conversations saved | Requests inside the target |
|---|---|
| 0 | 19 of 32, then 5 of 32 |
| 10 (normal) | 2 of 32, then 1 of 32 |
| 40 | 32 of 32, both times |

Saving 10 was no better than saving none. Caching doesn't fade gently as you run short: if each person's notes are thrown out just before they return, it all goes at once.

The first two rows also vary a lot between runs. A struggling server depends on luck, such as who happens to ask at the same moment.

## 4. What it costs

Speed here is bought with memory:

```text
Memory now everyone has left: 6.0 GB in use. 10 saved conversations should need 4.8 GB of it
```

```text
Memory now everyone has left: 20.3 GB in use. 40 saved conversations should need 19.1 GB of it
```

So first work out how many conversations are *active*, meaning started and likely to continue. Then use the budget from [Operate 3](3-running-out-of-memory.md) to see if they fit. We used 40 for 16 people because the server also saves parts of conversations, not just whole ones. We didn't look for the smallest number that works. That's exercise 1.

## 5. Order matters

A server can only reuse the *start* of a prompt, up to the first difference. That gives you a free speedup when writing prompts:

- **Put what never changes first:** instructions, tools and documents.
- **Put what changes last:** the question, the date, the user's name.

![A server can reuse a prompt only up to the first word that changed.](../diagrams/same_start.svg)

One changing word at the top, such as today's time, makes everything after it new. This load tester uses that on purpose. Each `chat` and `document` prompt starts with a different number, so that nothing gets reused by accident.

## Try it

Guess before you run each one.

1. **Find the smallest cache that works** for these 16 people. Try 20.
   ```bash
   uv run -m operate.serve --copy-saved --spare 4 --prompt-cache-size 20
   ```
2. **Remove the pauses.** Go back to the normal cache size of 10, and leave out `--think 4`. Most of the re-reading disappears. Why?
   ```bash
   uv run -m operate.load followup --users 16
   ```

## Check yourself

<details>
<summary>In exercise 1, was 20 enough?</summary>

Nearly. 23 of 32 requests met the target, against 32 with a cache of 40. The typical first word was fine at 0.8 seconds, but the unluckiest person waited 4.5.
</details>

<details>
<summary>In exercise 2, why is a cache of 10 suddenly enough to avoid most re-reading?</summary>

Each person asks again the instant their answer ends, so their notes are still the newest and haven't been thrown out. It's a warning about load tests: ours hid this problem until we made the users behave like people.
</details>

<details>
<summary>Your app begins every prompt with "The time is 14:32:07". What's wrong?</summary>

The start changes every second, so nothing after it can be reused. Move it to the end.
</details>

<details>
<summary>You restart the server at lunchtime. What will people notice?</summary>

The saved notes are gone, so everyone's next message is slow while their conversation is read again. [Operate 7](7-keeping-it-running.md) measures this.
</details>

**Next:** [Operate 6: Choosing a setup](6-choosing-a-setup.md)

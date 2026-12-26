# Operate 4: The long prompt problem

**You'll learn:** how one person's long prompt slows down everyone else, and how to limit the damage.
**Time:** about 25 minutes. **You need:** [Operate 3](3-running-out-of-memory.md).

Four people are happily chatting. Then a fifth pastes in a whole book. What do the first four notice?

## 1. A quiet room

This lesson uses the memory settings from the last one. Start the server:

```bash
uv run -m operate.serve --copy-saved --spare 4
```

```bash
uv run -m operate.load chat --users 4 --rounds 3
```

```text
         first word (s)     tokens/s each     tokens/s   met
 users   typical  worst    typical  worst    together   target
     4      0.22   0.49        145    121         440   12/12
```

```text
Longest pause in the middle of an answer: typically 0.03 s, worst 0.04 s
```

That last line is new. It's the longest time an answer froze after it had started.

## 2. Add the book

`--guest book` adds one more person, who sends prompts of 16,000 tokens over and over. Only the four people chatting are measured.

```bash
uv run -m operate.load chat --users 4 --rounds 3 --guest book
```

```text
         first word (s)     tokens/s each     tokens/s   met
 users   typical  worst    typical  worst    together   target
     4      0.83   1.52         30     21         103   12/12
```

```text
Longest pause in the middle of an answer: typically 0.29 s, worst 0.51 s
```

Everyone is still inside the target, but writing fell from 145 tokens per second to 30. A fifth *chatting* user would hardly have been noticed.

## 3. Two kinds of damage

**The book gets read in between.** The GPU can't read the book and write answers in the same step, so the server alternates: a chunk of book, then a token for everyone.

**Everyone is stretched to fit.** In a batch, all conversations are padded to the length of the longest, so they form a neat block. A 100-token chat next to a 16,000-token book is handled as if it were 16,000 tokens long. That costs time on every token, and memory too: this run used 14.7 GB, against 1.5 GB without the book.

## 4. How big a bite?

The server reads long prompts in chunks of 2,048 tokens. What if it read the whole book in one go? Predict who wins and who loses.

```bash
uv run -m operate.serve --copy-saved --spare 4 --prefill-step-size 16384
```

```text
         first word (s)     tokens/s each     tokens/s   met
 users   typical  worst    typical  worst    together   target
     4      0.54   6.12         23     20          77   9/12
```

```text
Longest pause in the middle of an answer: typically 1.92 s, worst 3.71 s
```

People watched their answers stop for up to 3.7 seconds. We repeated it and got 3.7 again.

Small bites should be kinder, then. Here is every size, including what the book's owner sees when nobody else is around:

| Chunk size | Longest freeze for people chatting | First word for the book, alone |
|---|---|---|
| 256 | 0.24 s | 3.7 s |
| 2,048 (normal) | 0.51 s | 1.9 s |
| 16,384 | 3.71 s | 2.5 s |

![Small bites of a long prompt pause everyone briefly; one giant bite freezes them for seconds.](../diagrams/bites.svg)

Tiny chunks give the smoothest chat, but the book takes twice as long, because small bites use the GPU poorly. Giant chunks were worse for *both*. The normal setting is a sensible middle, and now you know what you'd trade by moving it.

## 5. What to do about it

The chunk size only softens the first kind of damage. For the second, you need to keep long prompts away from short ones:

- **Limit prompt length,** and tell people what the limit is.
- **Run a second server** for long documents, if you have the memory or another Mac. Two servers on one Mac still share its GPU.
- **Reuse what was already read,** so a long prompt is only slow once. That's the [next lesson](5-dont-read-it-twice.md).

## Try it

Guess before you run each one.

1. **Swap the guest.** How much harm does a 4,000-token document do, compared with the book?
   ```bash
   uv run -m operate.load chat --users 4 --rounds 3 --guest document
   ```
2. **Try a chunk size of 1,024.** Is it better than the normal setting for your target?
   ```bash
   uv run -m operate.serve --copy-saved --spare 4 --prefill-step-size 1024
   ```

## Check yourself

<details>
<summary>The average speed on your dashboard looks fine, but people say answers "freeze". What do you measure?</summary>

The longest pause within an answer, and its worst case. An average over the whole answer hides a freeze.
</details>

<details>
<summary>Why does one long conversation use memory for people with short ones?</summary>

A batch is one block, as wide as its longest conversation. Short ones are padded to match.
</details>

<details>
<summary>Would a chunk size of 1 make chat perfectly smooth?</summary>

It would make reading as slow as writing. The book would take minutes, and it would slow everyone's writing for all of that time.
</details>

**Next:** [Operate 5: Don't read it twice](5-dont-read-it-twice.md)

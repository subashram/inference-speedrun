# Operate 3: Running out of memory

**You'll learn:** what fills a server's memory, how to predict it, and what to do when the prediction is wrong.
**Time:** about 30 minutes. **You need:** [Operate 2](2-more-than-one-user.md).

At the end of the last lesson, 16 people sending documents pushed the server to 74 GB, with a model of about 1 GB. Where did it all go? We'll work out what it *should* be, measure it, and chase the difference.

## 1. Every conversation takes up room

To avoid reading a conversation again for every new word, the server keeps notes on each token: one key and one value in every layer. You met those in [lesson 2](../lessons/2-inside-a-layer.md). These notes are called the **KV cache**.

For Qwen3-0.6B, that's 28 layers × 2 × 8 heads × 128 numbers × 2 bytes. It comes to 112 KB for every token.

```bash
uv run -m operate.budget --users 8 --tokens 4200 --saved 10
```

```text
One token of conversation: 112 KB
One conversation of 4,200 tokens: 0.48 GB

The model                      1.2 GB
8 people's conversations       3.9 GB
10 saved conversations         4.8 GB
Total                          9.9 GB
```

The model isn't the big item. **Conversations are.** Three long ones outweigh this model.

"Saved conversations" are finished ones, kept in case the person comes back. mlx-lm keeps up to 10 by default.

## 2. Now measure it

```bash
uv run -m operate.serve
```

```bash
uv run -m operate.load document --users 8
```

```text
Memory at its fullest: 17.9 GB in use, plus 14.9 GB spare
Memory now everyone has left: 15.2 GB in use. 10 saved conversations should need 4.7 GB of it
Most memory the server has used since it started: 33.4 GB
```

We predicted 9.9 GB and got 33.4. Before you read on, look at those lines. Which number is the strangest?

## 3. The first culprit: a promise to copy

It's the second line. Nobody is using the server, yet it holds 15.2 GB. The model and the 10 saved conversations should need about 6.

People in a batch share one big block of memory. When someone finishes, mlx-lm asks MLX to copy their part out, so the block can be thrown away. But MLX is **lazy**: it notes the request and does the work only when someone needs the result. Until they do, the whole block has to stay.

So a saved conversation can hold on to everyone else's as well. The server's own count only includes the part it meant to keep, which is why it looks innocent.

This is a bug in mlx-lm 0.32.2, and it was still in the latest code when we checked in December 2026. Other people [found it too](https://github.com/ml-explore/mlx-lm/issues/2119), and the maintainers plan to replace this part of the code. If your numbers look healthy without the fix, you may have a newer version.

The fix is to make the copy straight away, which takes one line in [serve.py](serve.py):

```python
mx.eval(saved.keys, saved.values)
```

Restart the server with that line switched on, and run the same test:

```bash
uv run -m operate.serve --copy-saved
```

```text
Memory at its fullest: 10.4 GB in use, plus 13.7 GB spare
Memory now everyone has left: 5.9 GB in use. 10 saved conversations should need 4.7 GB of it
Most memory the server has used since it started: 24.7 GB
```

Memory in use is now 10.4 GB, close to the 9.9 we predicted. The server had been telling us something was wrong, but only because we'd done the sum first.

## 4. The second culprit: spare memory

The other 13.7 GB is **spare**. When MLX finishes with memory, it keeps it for next time, because asking macOS for more is slow. Unless you set a limit, the pile can get very large.

```bash
uv run -m operate.serve --copy-saved --spare 2
```

```text
Memory at its fullest: 10.7 GB in use, plus 1.9 GB spare
Memory now everyone has left: 5.9 GB in use. 10 saved conversations should need 4.7 GB of it
Most memory the server has used since it started: 13.1 GB
```

| Server | Peak memory | Writing speed, each |
|---|---|---|
| As it comes | 33.4 GB | 38 tokens/s |
| Saved conversations really copied | 24.7 GB | 35 tokens/s |
| ...and at most 2 GB spare | 13.1 GB | 32 tokens/s |

That's 20 GB back. Speed may have dropped a little, but from one run each we can't tell that from chance.

![Two settings take peak memory from 33.4 GB to 13.1, near the 9.9 GB we predicted.](../diagrams/memory_fixes.svg)

## 5. Set your limits

Use the budget to decide what to allow. The levers, roughly in the order to try them:

| Lever | What you give up |
|---|---|
| Fix leaks, limit spare memory | Little or nothing |
| Save fewer conversations (`--prompt-cache-size`) | Returning users wait longer ([Operate 5](5-dont-read-it-twice.md)) |
| Limit how long a prompt can be | Some requests get refused |
| Fewer people per batch (`--decode-concurrency`) | Others wait for a place |
| A smaller model, or one with smaller notes per token | Possibly quality ([Operate 6](6-choosing-a-setup.md)) |

Leave room for macOS and your other apps. If the Mac runs short, everything slows down, and macOS may close the server.

## Try it

Guess before you run each one.

1. **Plan for longer prompts.** How much would 8 people need with 32,000-token conversations?
   ```bash
   uv run -m operate.budget --users 8 --tokens 32000 --saved 10
   ```
2. **Save only one conversation,** without the fix. How much of the leak goes away, and why?
   ```bash
   uv run -m operate.serve --prompt-cache-size 1
   ```
3. **Find the leak yourself.** Delete the `mx.eval` line in [serve.py](serve.py), run `--copy-saved` again, and check that the memory comes back. Then put the line back.

## Check yourself

<details>
<summary>A model's file is 5 GB and your Mac has 16 GB. Is that enough to serve four people?</summary>

You can't tell yet. You need the memory per token and the length of their conversations. Short chats may fit easily. Four long documents may not.
</details>

<details>
<summary>Why did doing the sum first matter?</summary>

33 GB doesn't look wrong by itself. It looks wrong next to a prediction of 9.9. Without one, you might have bought a bigger Mac to house a bug.
</details>

<details>
<summary>Is spare memory a leak?</summary>

No. MLX will reuse it, and a limit gives it back. A leak is memory that is held for no purpose.
</details>

**Next:** [Operate 4: The long prompt problem](4-the-long-prompt-problem.md)

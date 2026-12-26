# Operate 2: More than one user

**You'll learn:** what happens when people share a model, and how to find how many your Mac can serve.
**Time:** about 30 minutes. **You need:** a target from [Operate 1](1-what-slow-feels-like.md).

One person gets about 150 tokens per second. If four people ask at once, does each get a quarter of that? Write down your guess.

## 1. The obvious way: wait your turn

Stop the server from the last lesson with Ctrl-C, and start one that serves one person at a time:

```bash
uv run -m operate.serve --one-at-a-time
```

Then, in the other terminal:

```bash
uv run -m operate.load chat --users 1 2 4 8 --note "one at a time"
```

Each pretend user asks a question, waits for the answer, and immediately asks another. This takes about 50 seconds.

```text
         first word (s)     tokens/s each     tokens/s   met
 users   typical  worst    typical  worst    together   target
     1      0.04   0.05        152    149         146   2/2
     2      1.01   1.12        136    119         131   4/4
     4      3.07   3.45        138    116         127   0/8
     8      7.12   7.41        136    115         126   0/16
```

Writing speed held up, because whoever has the model has all of it. Everyone else sits in silence. With 8 users, the typical wait is 7 seconds.

The **together** column is what the server produces for everyone combined. It never grows. The Mac is doing one person's work, whoever is waiting.

## 2. The better way: batching

Restart the server without the option:

```bash
uv run -m operate.serve
```

It now writes a token for *every* user in each step. On a Mac with 16 GB of memory, leave out 32 and 64: this run peaked at 17 GB.

```bash
uv run -m operate.load chat --users 1 2 4 8 16 32 64 --note batched
```

```text
         first word (s)     tokens/s each     tokens/s   met
 users   typical  worst    typical  worst    together   target
     1      0.05   0.05        160    158         152   2/2
     2      0.23   0.30        176    170         277   4/4
     4      0.18   0.48        117    105         405   8/8
     8      0.28   0.54        131    126         810   16/16
    16      0.31   0.55         61     51         865   32/32
    32      0.36   0.67         48     44        1396   64/64
    64      3.79   4.02         35     32        1132   7/128

Most users with everyone inside the target (first word within 2 s, then 15 tokens/s): 32
```

Same Mac, same model, same questions: **2 users became 32.** We ran both setups twice and got 2 and 32 each time.

Eight people each got about four-fifths of the speed of one person alone. Sharing doesn't have to mean dividing.

![One at a time, people queue in silence; in a batch, everyone starts almost at once.](../diagrams/batching.svg)

## 3. Why sharing is nearly free

To write one token, the chip reads the whole model from memory. For one user, that reading is the main limit, and the arithmetic is quick.

With 8 users, the server reads the model once and uses it 8 times. It's like a bus: the trip costs about the same with one passenger or eight. The server's own work around each step is shared too.

![One at a time is a taxi: everyone else waits. Batching is a bus: the same trip carries them all.](../diagrams/taxi_or_bus.svg)

It can't go on forever. As the batch grows, the arithmetic catches up and each person slows down. Even so, the total was still climbing at 32 users.

## 4. Why it breaks at 64

Look at which wait went wrong. At 64 users, writing was still twice as fast as the target, but the first word took nearly 4 seconds.

The server allows 32 people in a batch, so the other 32 queue, just as in section 1. **That's a setting, not the limit of the Mac.** When you find your number, always ask which one you've hit.

There's a smaller delay too. Most first words take 0.2 to 0.6 seconds with company, against 0.05 alone. Once it's writing, this server only lets newcomers in about twice a second.

## 5. Your number, and what it doesn't tell you

You can now say: "This Mac serves 32 people within our target." Finish the sentence properly:

- **With this model.** Qwen3-0.6B is tiny. The number will be far lower for a model you'd use at work.
- **With these requests.** Short questions, and answers of 96 to 160 tokens.
- **With these users.** Ours never pause to read or think. Real people do, so 32 busy users could be a much larger team. Add `--think 5` to give them pauses of about 5 seconds.
- **At these steps.** We tried 32 and 64, and nothing in between.

## Try it

Guess before you run each one.

1. **Use your own target** from the last lesson. Does your number change?
   ```bash
   uv run -m operate.load chat --users 1 4 16 32 --first 1 --speed 50
   ```
2. **Change the setting.** Restart the server with a batch limit of 8. What happens to each wait at 16 and 32 users?
   ```bash
   uv run -m operate.serve --decode-concurrency 8
   ```
   ```bash
   uv run -m operate.load chat --users 8 16 32
   ```
3. **Send documents.** Restart the server normally first. Watch the memory line at the end: ours reached 34 GB with 8 users, so stop at 2 on a small Mac.
   ```bash
   uv run -m operate.load document --users 1 2 4 8
   ```

## Check yourself

<details>
<summary>In exercise 2, a smaller batch made writing faster for those being served. Why might you still not want it?</summary>

The others wait longer to start. With 32 users we saw 97 tokens per second each instead of 48, but the first word took 4 seconds instead of 0.4, so nobody met the target. The setting trades one wait for the other.
</details>

<details>
<summary>In exercise 3, how many document users did our Mac serve?</summary>

12, against 32 for short questions. At 16, writing fell to 11 tokens per second each and memory peaked at 74 GB. Your number belongs to a kind of request, not to a Mac.
</details>

<details>
<summary>Your server handles 10 users and you need 20. What do you check before buying another Mac?</summary>

Which wait fails first, and whether a setting is causing it. If it's the first word, look for a queue or long prompts. If it's writing speed, the chip is probably full, and a smaller model may help.
</details>

<details>
<summary>A server advertises 1,396 tokens per second. What should you ask?</summary>

"For how many users, and how fast for each?" Here it meant 48 each for 32 people. One person alone got 160.
</details>

**Next:** [Operate 3: Running out of memory](3-running-out-of-memory.md)

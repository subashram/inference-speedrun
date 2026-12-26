# Operate 7: Keeping it running

**You'll learn:** what happens when things go wrong, and how to be ready.
**Time:** about 30 minutes, plus an hour unattended. **You need:** [Operate 6](6-choosing-a-setup.md).

A setup that works on a quiet afternoon isn't finished. Here we break ours on purpose, while nobody depends on it. This lesson goes back to the small model.

## 1. Too many people

Someone shares the link, and 100 people ask at the same moment. Predict: do they all wait, or do some get errors?

```bash
uv run -m operate.serve --copy-saved --spare 4
```

```bash
uv run -m operate.drill overload
```

```text
100 people asked at once
  answered:         31
  told it was busy: 0
  failed:           69
```

We expected a long queue. Instead, 69 people got a broken connection with no explanation. mlx-lm uses Python's simple web server, which lets only 5 new connections wait at the door. In a sudden rush, it hangs up on the rest.

It varies, too. In an earlier run 67 people got through, but the unluckiest waited 5.6 seconds. Without a limit you get a lottery.

It's better to say no clearly. This allows 32 requests at once and tells everyone else to try again:

```bash
uv run -m operate.serve --copy-saved --spare 4 --most-requests 32
```

```text
100 people asked at once
  answered:         32
  told it was busy: 68
  failed:           0
  first word:       typically 0.4 s, worst 0.6 s
```

![Without a limit 69 of 100 people got a broken connection; with one, 68 were told to try again.](../diagrams/overload.svg)

About the same number got answers. But they got them quickly, and the others know what happened. An app can wait a few seconds and try again on their behalf.

Where does 32 come from? It's the number you measured in [Operate 2](2-more-than-one-user.md). **That's what the number is for.**

## 2. People who leave

Someone closes the tab halfway through a long answer. Does the server keep writing to nobody?

```bash
uv run -m operate.drill hangup
```

```text
Alone:                       first word 0.05 s, then 126 tokens/s
With 30 others writing:      first word 0.14 s, then 81 tokens/s
After those 30 hung up:      first word 0.07 s, then 193 tokens/s
```

It stops, and the speed comes back. Not every server or app does this, so test yours. An app in between can hide the problem by keeping its own connection open after the user has gone.

## 3. A crash

This drill starts its own server, so stop yours first. It kills the server in the middle of four answers, then starts it again:

```bash
uv run -m operate.drill restart --server "--copy-saved --spare 4"
```

```text
Killed with 4 answers in progress: 4 of them were cut off
Back and answering after 1.2 s
A returning user's first word: 0.09 s before, 0.27 s after
Tokens it remembered for them: 4,040 before, 1 after
```

Two costs: answers in progress are lost, and so are all the saved conversations from [Operate 5](5-dont-read-it-twice.md). Everyone's next message is read from the beginning, all at about the same time. So the minutes *after* a restart are often the slowest of the day.

Our 1.2 seconds is for a tiny model. A large one takes longer to load, so time your own.

## 4. An ordinary hour

Some problems only show up slowly, such as the leak in [Operate 3](3-running-out-of-memory.md). So run six people for an hour and look for anything that creeps:

```bash
uv run -m operate.serve --copy-saved --spare 4
```

```bash
uv run -m operate.drill soak
```

Here are the first and last three minutes of ours. We stopped after 20 minutes, so an hour of yours will tell you more:

```text
minute   answered  failed   first word (s)   tokens/s    memory (GB)
                            typical  worst      each   in use  spare
     1        139       0       1.01   1.57        97      2.3    4.0
     2        140       0       0.92   1.49        98      1.8    0.7
     3        155       0       0.50   1.44       103      1.9    4.0
```

```text
    18        138       0       1.00   1.53        98      2.3    4.0
    19        141       0       0.79   1.56        98      2.3    0.1
    20        154       0       0.54   1.64       103      1.9    4.0
```

All 2,886 requests were answered. Compare the start with the end: the waits, the speed and the memory in use are about the same. Single minutes jump around, and so does spare memory, up to the limit we set. What you're looking for is a number that only ever goes one way.

## 5. Know before your users do

Watch four things. Each points to a different lesson:

| Watch | If it gets worse, suspect |
|---|---|
| Worst first word | A queue, long prompts or a cache that's too small ([2](2-more-than-one-user.md), [4](4-the-long-prompt-problem.md), [5](5-dont-read-it-twice.md)) |
| Writing speed for each person | Too many people, or one enormous prompt ([2](2-more-than-one-user.md), [4](4-the-long-prompt-problem.md)) |
| Memory | A leak, or conversations getting longer ([3](3-running-out-of-memory.md)) |
| Failed and refused requests | Overload or a crash (this lesson) |

mlx-lm has a `/health` page, but it only says that the server is alive. A server can be alive and useless. The better check is to send a real, short question every minute and time it.

## 6. Write the runbook

A **runbook** is one page that lets someone else fix things while you're away. [Ours](runbook.md) is filled in with the numbers from these lessons. Copy it and replace them with your own.

## What this course doesn't cover

Everything here runs on one Mac, for that Mac only. Before you let other people connect, you need logins, encryption and limits for each person. mlx-lm itself warns that its server has only basic security checks and isn't recommended for production. **Don't put it on the internet as it is.**

## Check yourself

<details>
<summary>Why turn people away when you could let them queue?</summary>

A short queue is fine. A long one means everyone waits, people press the button again, and the queue gets longer still. A quick "busy" keeps the promise to those you do serve.
</details>

<details>
<summary>The server restarted at 9:00 and people complain until 9:10. It was back in seconds. Why?</summary>

It lost its saved conversations, so everyone's documents and chats are being read again at once. It passes by itself. Restart at a quiet time if you can.
</details>

<details>
<summary>Your health check has been green all day, and users say it's broken. How?</summary>

The check may only prove that the program is running. It could be overloaded, stuck behind a huge prompt or giving nonsense. Test what users do.
</details>

**Next:** put it all together in the [final exercise](final-exercise.md).

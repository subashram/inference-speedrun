# Runbook: Qwen3-0.6B on an M5 Max

An example, filled in from the [operate lessons](1-what-slow-feels-like.md). Copy it, and replace every number with one you measured.

## What we promise

The first word within 2 seconds, then at least 15 tokens per second, for up to **32 people sending short questions** or **12 sending 4,000-token documents**.

## Start it

```bash
uv run -m operate.serve --copy-saved --spare 4 --prompt-cache-size 40 --most-requests 32
```

| Setting | Why |
|---|---|
| `--copy-saved` | mlx-lm 0.32.2 holds on to far too much memory without it |
| `--spare 4` | Stops unused memory piling up |
| `--prompt-cache-size 40` | Room for about 16 people to come back to a long document |
| `--most-requests 32` | More than this, and people miss the target. They're told it's busy |

We tested these settings together. Memory peaked at 32 GB, so on a smaller Mac, save fewer conversations and lower the limits.

Stop it with Ctrl-C. Restart at a quiet time, because everyone's saved conversations are lost.

## Is it well?

```bash
uv run -m operate.load chat --users 1
```

Healthy is a first word in about 0.05 seconds, and 115 to 200 tokens per second, when nobody else is on. Expect it to be slower when people are.

## When something is wrong

| People say | Check | Then |
|---|---|---|
| "It says it's busy" | Are there really 32 people? | If it happens daily, you need more capacity |
| "Nothing happens for ages" | Long prompts? Did it just restart? Are more people returning than it can save? | Wait after a restart. Otherwise limit prompt length or save more conversations |
| "It types slowly" | How many people? Is anyone sending something huge? | Limit prompt length, or lower `--most-requests` |
| "It froze halfway" | A very long prompt being read | Check that nobody raised `--prefill-step-size` |
| "It was cut off" | Is the server still running? | Restart it, and look at what it printed last |
| The whole Mac is slow | `http://127.0.0.1:8080/memory` | Save fewer conversations, then restart |

## Before changing anything

1. Write down what you expect to happen.
2. Change one thing, and run the same load test before and after.
3. If you changed the model, run `uv run -m operate.quality` too.

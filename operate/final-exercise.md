# Final exercise: defend your setup

Pick a scenario, or use a real one from your work. Then answer one question with evidence: **how many of these people can your Mac serve?**

| Scenario | What makes it hard |
|---|---|
| **Office chat** for 20 people | Few are active at once, but they pause and come back. Closest test: `followup --think 20` |
| **Five coding agents** | They share long instructions, never pause, and need fast writing. Closest test: `agent` |
| **Reading reports** for a team of 8 | Every prompt is long and different. Closest test: `document` or `book` |

## Steps

1. **Set a target** for these people, and say why it suits them. ([Operate 1](1-what-slow-feels-like.md))
2. **Predict** how many you can serve, and what will run out first: the queue, the chip or the memory. Write it down now.
3. **Budget** the memory. ([Operate 3](3-running-out-of-memory.md))
4. **Choose** a model, and check it on 20 questions of your own. ([Operate 6](6-choosing-a-setup.md))
5. **Measure.** Find the number where it breaks, twice.
6. **Improve one thing.** Predict its effect first, then measure again.
7. **Break it** with all four drills. ([Operate 7](7-keeping-it-running.md))
8. **Write the [runbook](runbook.md).**

## You're done when

- You can say: "This Mac, with this model and these settings, serves **N** people within this target."
- You know **what stops it at N**, and what you'd change to go further.
- You can explain **where your prediction was wrong**. This is the part worth keeping.
- Someone else could run it from your runbook.

The tests are simplified, so say how your real users differ from them. A number with honest limits is worth more than a bigger one without them.

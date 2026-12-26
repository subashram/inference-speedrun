# Build 3: Sharing the work

**You'll learn:** when splitting a job between the GPU and the Neural Engine helps, why it usually doesn't, and what it takes to make it work.
**Time:** about 45 minutes. **You need:** the [layers track](../layers/README.md).

Your Mac has a GPU, a Neural Engine and a CPU, and most engines use only the GPU. Frankenstein's big idea is to use all of them at once, on the same layer. Let's try it.

## 1. Work out the best case

On our eight MLP steps with 2,048 tokens, the GPU takes 6.4 ms and the Neural Engine takes 23.5.

The Neural Engine is 3.7 times slower, but it would be doing work the GPU then doesn't have to. If the two split it perfectly, the time would be:

```
1 ÷ (1 ÷ 6.4 + 1 ÷ 23.5) = 5.0 ms
```

That's **1.27x at the very best**. The slower the helper, the less it can add, however clever your code is. Always do this sum first.

## 2. Try it

The MLP handles each token separately, so splitting is easy: some tokens go to each chip. This gives the Neural Engine 256 of the 2,048:

```bash
uv run -m layers.share --neural 256 --predict 1.2
```

```text
Apple M5 Max, 8 MLP steps on 2,048 tokens, 256 of them on the Neural Engine

GPU alone, all the tokens             6.53 ms  (6.48-6.82)
GPU alone, stopping after every step  8.36 ms  (8.36-8.53)
GPU, only its share                   5.91 ms  (5.65-6.10)
Neural Engine, only its share         2.82 ms  (2.81-2.97)
Together, meeting once at the end     5.71 ms  (5.62-6.09)
Together, meeting after every step    8.68 ms  (8.56-8.72)

Predicted:  1.20x
Measured:   0.75x
Answers:    ok

```

There are two results here, and they disagree.

**Meeting once at the end: faster.** The GPU is spared some work, the Neural Engine finishes in time, and the total falls by about 13%.

**Meeting after every step: slower than the GPU alone.** And this is the one a real model needs. Between MLP steps comes attention, where every token looks at the others, so all the pieces have to be back together.

## 3. Where did the time go?

Look at the second line. The GPU *alone*, made to stop after every step, takes 8.4 ms instead of 6.5. Nothing is shared and nothing is copied. **Just stopping eight times costs about 2 ms.**

A GPU works best with a long queue of jobs. Each time you stop to look at a result, it finishes, tells the CPU, waits for Python, and starts up again.

So the Neural Engine saved a little under 1 ms, and meeting it after every step cost about 3.

![Sharing saves time if the chips meet once, but stopping after every step costs more than it saves.](../diagrams/meeting.svg)

## 4. Choose the split

| Tokens on the Neural Engine | Meeting once | Meeting every step |
|---|---|---|
| 0 (GPU alone) | 6.4 to 6.6 ms | |
| 128 | 6.2 ms | 9.4 ms |
| **256** | **5.7 ms** | 8.7 ms |
| 512 | 6.5 ms | 11.9 ms |

Give the helper too little, and it hardly helps. Give it too much, and the GPU waits for it. At 512 tokens the Neural Engine needs 6.5 ms, as long as the GPU would take to do *everything*.

The best split depends on the chip, so it has to be measured on each one.

## 5. A mistake we made

Our first version took **24 ms** when meeting every step, not 8.7. We nearly blamed the hardware.

The Neural Engine's answers come back through Core ML as 32-bit numbers. Joining them to the GPU's 16-bit ones made *everything* 32-bit from then on. It's the same trap as in [Tune 3](../tune/3-smaller-numbers.md), and we fell into it after writing that lesson.

What gave it away was timing the same step with different inputs. It was three times slower with some than with others, though they held similar numbers. The only thing left was their type.

**When something is much slower than your estimate, suspect your code before the chip.**

## 6. So how does Frankenstein do it?

By attacking the cost of meeting. From its README and code:

| Our version | Frankenstein |
|---|---|
| Stops the GPU and returns to Python each time | Written in Objective-C++. The chips signal each other directly with *shared events*, so the GPU's queue keeps going |
| Copies data in and out of Core ML | Both chips use the *same* memory, through `IOSurface` |
| Uses Core ML, Apple's public route | Calls Apple's private Neural Engine framework directly |
| One helper | Neural Engine, and the CPU's matrix unit too |

That's a lot of work, and it has a price. A private framework can change with any macOS update, and nobody at Apple has promised to keep it working. We haven't measured how much each of these gains.

Is it worth it? Use the sum from section 1. On a chip whose GPU has Neural Accelerators, the helpers have little to add. Where the GPU is weaker, such as an M3 or M4, the same helper is a bigger share of the total, and the best case improves. That's a prediction, and you can test it if you have one.

## 7. Better ways to share

Splitting every step is the hardest way to use several chips. These need far fewer meetings:

- **Separate jobs.** Run a small model on the Neural Engine, such as speech recognition, while the GPU writes text. They never need to meet.
- **A guesser.** In speculative decoding, a small model guesses several tokens and the big one checks them. They meet once per guess, not once per layer.
- **Saving power.** The Neural Engine is slower here, but Apple designed it to use less energy. On a battery, that might matter more than speed. We haven't measured it.

## Try it

1. **Predict your best split.** Run 128, 256 and 512 on your Mac. Then use the two "only its share" lines to work out a better number, and test it.
2. **Meet less often.** Change `EveryStep` so that the chips meet every *two* steps. How many meetings can you afford before sharing stops paying?

## Check yourself

<details>
<summary>A helper chip is ten times slower than your GPU. What's the most it can add?</summary>

About 10%. In the time the GPU does ten parts, the helper does one, so together they do eleven. Any cost of meeting comes out of that 10%.
</details>

<details>
<summary>Why can the MLP be split by token, but not attention?</summary>

The MLP looks at each token on its own. In attention, tokens look at each other, so each chip would need the other's keys and values first.
</details>

<details>
<summary>Someone says their engine uses "every chip at once". What would you ask?</summary>

How fast is it with only the GPU, on the same Mac with the same model? Using more chips isn't the goal. Finishing sooner is.
</details>

**That's the Build path.** You've written GPU code that keeps up with MLX and seen what sharing really costs. Next, try an open question from the [ideas list](../README.md#ideas-to-try), or see how to [serve real people](../README.md#operate-serve-real-people).

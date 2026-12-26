# Lesson 1: From text to the next word

**You'll learn:** what a language model does, start to finish, before we look inside it.
**Time:** about 20 minutes. **You need:** the Qwen3 weights ([set up](../README.md#set-up)).

A language model does one thing: given some text, it scores every possible next piece of text. Chatting, coding and translating are all that one step, repeated.

![Text becomes tokens, vectors and scores, one token is picked, and the loop repeats.](../diagrams/writing_loop.svg)

Run the lesson, then read along:

```bash
uv run -m lessons.lesson1
```

The code is in [lesson1.py](lesson1.py). It uses the same engine you'll speed up later, [000_baseline.py](../engines/000_baseline.py).

## 1. Text becomes tokens

Models work with numbers, so the text is first cut into pieces called **tokens**. Each has a fixed number.

```text
      785  'The'
     6722  ' capital'
      315  ' of'
     9625  ' France'
      374  ' is'
```

The space belongs to the word after it. Common words are one token, and rarer ones are split: "unbelievable" becomes `un`, `belie`, `vable`. When people talk about "tokens per second", this is what they're counting.

![Text is cut into tiles called tokens, and each kind of tile has its own number.](../diagrams/cutting_text.svg)

## 2. Tokens become vectors

Token 9625 is just a label. To work with it, the model looks up row 9625 in a big table. That row, a list of 1,024 numbers, is the token's **vector**. In the engine it's one line:

```python
x = self.w["model.embed_tokens.weight"][mx.array(ids)]
```

Nobody chose those numbers. They were learned in training, and words used in similar ways ended up with similar vectors:

```text
   Closest to ' Monday': 'Monday', ' Tuesday', ' Wednesday', ' Thursday', ' Friday', ' monday', ' Saturday'
```

This table is large: 156 million numbers, or 26% of the whole model.

## 3. The model scores every possible next token

The vectors pass through 28 layers, which are [lesson 2](2-inside-a-layer.md). For now, treat them as a box. Out of it comes a score for each of the 151,936 tokens in the table. A function called **softmax** turns the scores into percentages:

```text
    65.7%  ' Paris'
     2.8%  ' located'
     2.4%  ' the'
     1.6%  '...'
     1.4%  ' ____'
```

The model doesn't return "Paris". It returns percentages, and we choose what to do with them.

## 4. It does this at every position

Look at the shape of the scores: 5 positions, not 1. The model predicts what comes after *every* token:

```text
   after 'The'        it expects ' Question'    1.4%
   after ' capital'   it expects ' of'         64.3%
   after ' of'        it expects ' the'        61.6%
   after ' France'    it expects ' is'         77.1%
   after ' is'        it expects ' Paris'      65.7%
```

After "The" almost anything could follow, so its best guess gets only 1.4%. Each extra word narrows it down.

When writing, we only need the last row. The baseline computes all of them anyway, which is wasteful. Fixing that is the first speedup in the [log](../LOG.md).

## 5. Pick one, add it to the end, repeat

```text
   read  5 tokens, wrote ' Paris'
   read  6 tokens, wrote '.'
   read  7 tokens, wrote ' The'
   read  8 tokens, wrote ' capital'
```

This loop is all of `generate` in the engine. It always takes the top token, which is called **greedy** decoding. It gives the same answer every time, so it's ideal for checking that a speedup didn't break anything.

Now look at the numbers on the left. To write the 8th token, the engine reads all 12 tokens before it, including the ones it has already read. Every token gets slower than the last. **Most of this course is about fixing that line.**

## Try it

Guess what will happen before you run each one.

1. **Change the country.** Will it be more or less sure than it was about Paris?
   ```bash
   uv run -m lessons.lesson1 "The capital of Japan is"
   ```
2. **Add some randomness.** Temperature lets less likely tokens win sometimes. Run this three times, then try 0.3 and 3.
   ```bash
   uv run -m lessons.lesson1 --temperature 1 -n 15
   ```
3. **Explore the table.** What will be close to a number? What about a color? Keep the space at the start.
   ```bash
   uv run -m lessons.lesson1 --word " seven"
   ```

## Check yourself

<details>
<summary>Why might the same question get a different answer each time in a chat app?</summary>

The app is probably using a temperature above 0, so it picks at random, favoring the likelier tokens. The model's percentages are the same each time.
</details>

<details>
<summary>The model was 65.7% sure of "Paris". Does that mean it's right 65.7% of the time?</summary>

No. It means "Paris" got 65.7% of the score as the next piece of text. Other continuations, such as "located", could also lead to a correct sentence.
</details>

<details>
<summary>A prompt has 1,000 tokens and you want 100 more. Roughly how many tokens does the baseline read in total?</summary>

About 105,000. It reads 1,000 for the first new token, 1,001 for the next, and so on up to 1,099. An engine that remembered its work would read about 1,100.
</details>

**Next:** [Lesson 2: Inside one layer](2-inside-a-layer.md)

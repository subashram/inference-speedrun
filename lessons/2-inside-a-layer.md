# Lesson 2: Inside one layer

**You'll learn:** what attention and the MLP do, and what each costs.
**Time:** about 30 minutes. **Before this:** [Lesson 1](1-next-word.md).

In lesson 1, vectors went into a box and scores came out. The box is 28 layers with the same design, one after another. Each layer is two lines:

```python
x = x + self.attention(self.norm(x, ...), ...)
x = x + self.mlp(self.norm(x, ...), ...)
```

- **Attention** lets each token collect information from the tokens before it.
- **The MLP** then processes each token on its own.

Both *add* their result to the vector instead of replacing it. Think of each token's vector as a page of notes that every layer adds to.

![A layer adds the results of attention and the MLP to the vector as it passes through.](../diagrams/one_layer.svg)

```bash
uv run -m lessons.lesson2
```

The code is in [lesson2.py](lesson2.py).

## 1. Attention: which words matter to this one?

Take "The cat slept because it was tired". To make sense of "it", the model needs to connect it to "cat". Attention is how it does that.

Each token makes three smaller vectors from its own:

| Name | Think of it as |
|---|---|
| **Query** | What am I looking for? |
| **Key** | What do I have to offer? |
| **Value** | What I'll hand over if you pick me |

Each query is compared with every key. Good matches get a high percentage, and the token collects a blend of the values in those proportions. Here is the heart of it, from `one_head`:

```python
scores = q @ k.T / size**0.5                 # how well does each query match each key?
weights = mx.softmax(scores + future, axis=-1)  # each row now adds up to 100%
return weights, weights @ v                  # blend the values using those percentages
```

And here are the real percentages. Find the row for "it":

```text
                The     cat   slept because      it     was   tired
        The     100       .       .       .       .       .       .
        cat      98       2       .       .       .       .       .
      slept      23      66      11       .       .       .       .
    because      23      31      37       9       .       .       .
         it       3      88       6       1       2       .       .
        was      52      18      21       1       6       2       .
      tired       9      62      22       0       6       1       0
```

**"it" puts 88% of its attention on "cat".** "tired" looks at "cat" too. Nobody programmed that. It was learned.

![The word it gives 88% of its attention to cat, and cannot see the words after it.](../diagrams/attention.svg)

Three things to notice:

- **The dots** are later words. A token can't look ahead, because when writing, those words don't exist yet. That's what `future` does.
- **"The" gets a lot of attention** for such a dull word. Models often use the first token as a parking spot when a head has nothing useful to look at.
- **This is one head.** Each layer has 16, all looking for different things, and their results are joined together. We picked layer 6, head 1 because it's easy to read. Most heads aren't.

**What it costs:** the grid compares every token with every other. Double the text and the grid is four times bigger. That's why long prompts are hard.

## 2. The MLP: each token on its own

Attention gathers information, and the MLP works on it. It stretches each vector to 3,072 numbers, switches some up and others down, and squeezes it back to 1,024.

```text
   Now hide every token except the last. Its result is:
   from the MLP:       the same
   from attention:     different
```

The MLP never looks at other tokens, so hiding them changes nothing. Attention depends on them completely.

**What it costs:** the MLPs hold 44% of the model's weights, more than any other part. The [layers track](../layers/README.md) runs this exact step on the CPU, GPU and Neural Engine.

## 3. Position: does word order matter?

Matching queries with keys says nothing about order. Left alone, attention would see a bag of words. So before comparing, the engine turns each query and key by an angle that depends on its position. This is **RoPE**, the `rope` function in the engine.

We can switch it off and see:

```text
   Compare 'dog bites man today' with 'man bites dog today'
   with position      'today' comes out different
   without position   'today' comes out the same
```

Without it, this attention step can't tell who bit whom.

## 4. Watching an answer form

The scores are normally worked out after the last layer. Nothing stops us from doing it early, to see what the model would say if it stopped there. For "The capital of France is":

```text
   layer  4  best guess ' not'        54.6%   vector size   0.5
```

```text
   layer 11  best guess ' a'          22.8%   vector size   1.4
```

```text
   layer 18  best guess '____'        78.5%   vector size   3.6
```

```text
   layer 22  best guess ' Paris'      55.1%   vector size   8.7
   layer 23  best guess ' Paris'      79.2%   vector size  10.3
   layer 24  best guess ' Paris'      95.5%   vector size  12.7
```

It starts with words that merely fit the grammar. In the middle it seems to expect a fill-in-the-blank question. "Paris" only appears at layer 22 of 0 to 27. Don't read too much into the early guesses, since those layers were never trained to be read this way.

The last column shows the vectors growing as each layer adds to them. That's why every step starts with `norm`: it brings them back to a standard size first.

## Try it

Guess first each time.

1. **Move the "it".** Here there are two animals. Which one will "it" pick?
   ```bash
   uv run -m lessons.lesson2 "The dog chased the cat because it was hungry"
   ```
2. **Look at other heads.** This one mostly uses the parking spot. One head in layer 15 nearly always looks at the word just before. Can you find it?
   ```bash
   uv run -m lessons.lesson2 --layer 20 --head 13
   ```
   <details>
   <summary>Show the answer</summary>

   Layer 15, head 3. Look for high numbers just left of the end of each row.
   </details>
3. **Ask something harder.** Does the answer still show up at about the same layer?
   ```bash
   uv run -m lessons.lesson2 --question "The opposite of hot is"
   ```

## Check yourself

<details>
<summary>Which part of a layer lets information move between words?</summary>

Only attention. The MLP and the normalization handle each token separately.
</details>

<details>
<summary>You add a word to the end of the sentence. Which rows of the attention grid change?</summary>

None of the existing ones. Tokens can't look ahead, so earlier rows stay exactly the same, and you only get one new row. The baseline works them all out again anyway. Remembering them is the idea behind the KV cache.
</details>

<details>
<summary>To add that one new row, what do you need to have kept from the earlier tokens?</summary>

Their keys and values, in every layer. The new token brings its own query, compares it with the old keys, and blends the old values. That's why it's called a KV cache.
</details>

**Next:** read all of [000_baseline.py](../engines/000_baseline.py). It's 92 lines, and you've now met every part of it.

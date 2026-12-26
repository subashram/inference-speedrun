"""Lesson 1: from text to the next word. Read lessons/1-next-word.md alongside.

    uv run -m lessons.lesson1 "The capital of France is"
"""

import argparse

import mlx.core as mx

from common import BASELINE, engine_module, load_model, tokenizer


def show(word):
    """Put quotes around a token so that spaces are visible."""
    return repr(word)


def top(logits, tok, n=5):
    """The n most likely next tokens, as (text, percent)."""
    chances = mx.softmax(logits)
    best = mx.argsort(-chances)[:n].tolist()
    return [(show(tok.decode([i])), 100 * chances[i].item()) for i in best]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("text", nargs="?", default="The capital of France is")
    parser.add_argument("--word", default=" Monday", help="word to find neighbours for")
    parser.add_argument("--temperature", type=float, default=0, help="0 always takes the top word")
    parser.add_argument("-n", type=int, default=8, help="tokens to write")
    args = parser.parse_args()
    tok = tokenizer()
    engine = engine_module(BASELINE).Engine(*load_model())

    print("1. Text becomes tokens")
    ids = tok.encode(args.text).ids
    for i in ids:
        print(f"   {i:>6}  {show(tok.decode([i]))}")

    print("\n2. Tokens become vectors")
    table = engine.w["model.embed_tokens.weight"]
    print(f"   The table has {table.shape[0]:,} rows of {table.shape[1]:,} numbers.")
    unit = table / mx.linalg.norm(table, axis=-1, keepdims=True)
    word = tok.encode(args.word).ids[0]
    closeness = unit @ unit[word]
    near = [i for i in mx.argsort(-closeness)[:8].tolist() if i != word]
    print(f"   Closest to {show(tok.decode([word]))}: " + ", ".join(show(tok.decode([i])) for i in near))

    print("\n3. The model scores every possible next token")
    logits = engine.logits(ids)
    print(f"   Scores: {logits.shape[0]} positions x {logits.shape[1]:,} tokens")
    for text, percent in top(logits[-1], tok):
        print(f"   {percent:5.1f}%  {text}")

    print("\n4. It does this at every position, not just the last")
    for i, row in zip(ids, logits):
        text, percent = top(row, tok, 1)[0]
        print(f"   after {show(tok.decode([i])):12} it expects {text:12} {percent:5.1f}%")

    print("\n5. Pick one, add it to the end, repeat")
    for _ in range(args.n):
        scores = engine.logits(ids)[-1]
        if args.temperature > 0:
            choice = mx.random.categorical(scores / args.temperature).item()
        else:
            choice = mx.argmax(scores).item()
        print(f"   read {len(ids):>2} tokens, wrote {show(tok.decode([choice]))}")
        ids.append(choice)
    print(f"\n   {tok.decode(ids)}")


if __name__ == "__main__":
    main()

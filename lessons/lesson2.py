"""Lesson 2: inside one layer. Read lessons/2-inside-a-layer.md alongside.

    uv run -m lessons.lesson2 "The cat slept because it was tired" --layer 6 --head 1
"""

import argparse

import mlx.core as mx

from common import BASELINE, engine_module, load_model, tokenizer
from lessons.lesson1 import show, top


def vectors_at(engine, ids, layer):
    """Run the layers below this one, to get the vectors that arrive at it."""
    x = engine.w["model.embed_tokens.weight"][mx.array(ids)]
    for i in range(layer):
        x = run_layer(engine, x, i)
    return x


def run_layer(engine, x, i):
    """The same two lines as the loop in 000_baseline.py."""
    name = f"model.layers.{i}"
    x = x + engine.attention(engine.norm(x, f"{name}.input_layernorm"), f"{name}.self_attn")
    return x + engine.mlp(engine.norm(x, f"{name}.post_attention_layernorm"), f"{name}.mlp")


def one_head(engine, x, name, head):
    """Attention for a single head, one step at a time. Returns (weights, output)."""
    length, size = x.shape[0], engine.c["head_dim"]
    shared = engine.c["num_attention_heads"] // engine.c["num_key_value_heads"]
    kv_head = head // shared  # two query heads share each key/value head

    q = engine.linear(x, f"{name}.q_proj").reshape(length, -1, size)[:, head]
    k = engine.linear(x, f"{name}.k_proj").reshape(length, -1, size)[:, kv_head]
    v = engine.linear(x, f"{name}.v_proj").reshape(length, -1, size)[:, kv_head]
    q = engine.rope(engine.norm(q, f"{name}.q_norm"))
    k = engine.rope(engine.norm(k, f"{name}.k_norm"))

    scores = q @ k.T / size**0.5  # how well does each query match each key?
    future = mx.triu(mx.full((length, length), -mx.inf), k=1)  # hide later tokens
    weights = mx.softmax(scores + future, axis=-1)  # each row now adds up to 100%
    return weights, weights @ v  # blend the values using those percentages


def biggest(x):
    return mx.abs(x).max().item()


def compare(a, b):
    """Same or different, allowing for tiny rounding differences."""
    return "the same" if biggest(a - b) < 1e-3 * biggest(a) else "different"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("text", nargs="?", default="The cat slept because it was tired")
    parser.add_argument("--layer", type=int, default=6, help="0 to 27")
    parser.add_argument("--head", type=int, default=1, help="0 to 15")
    parser.add_argument("--question", default="The capital of France is", help="used in part 4")
    args = parser.parse_args()
    tok = tokenizer()
    engine = engine_module(BASELINE).Engine(*load_model())
    ids = tok.encode(args.text).ids
    words = [tok.decode([i]).strip() for i in ids]
    name = f"model.layers.{args.layer}"

    print(f"1. Attention: where layer {args.layer}, head {args.head} looks "
          "(percent, each row adds up to 100)")
    x = vectors_at(engine, ids, args.layer)
    normed = engine.norm(x, f"{name}.input_layernorm")
    weights, _ = one_head(engine, normed, f"{name}.self_attn", args.head)
    width = max(7, *(len(w) + 1 for w in words))
    print("   " + " " * width + "".join(f"{w:>{width}}" for w in words))
    for i, word in enumerate(words):
        cells = [f"{100 * weights[i, j].item():.0f}" if j <= i else "." for j in range(len(words))]
        print(f"   {word:>{width}}" + "".join(f"{c:>{width}}" for c in cells))

    heads = engine.c["num_attention_heads"]
    parts = [one_head(engine, normed, f"{name}.self_attn", h)[1] for h in range(heads)]
    ours = engine.linear(mx.concatenate(parts, axis=-1), f"{name}.self_attn.o_proj")
    real = engine.attention(normed, f"{name}.self_attn")
    print(f"   All {heads} heads joined together, next to the engine's answer: {compare(ours, real)}")

    print("\n2. The MLP: each token on its own")
    h = x + real
    normed_h = engine.norm(h, f"{name}.post_attention_layernorm")
    hidden = engine.w[f"{name}.mlp.up_proj.weight"].shape[0]
    print(f"   Each vector goes from {x.shape[1]:,} numbers to {hidden:,} and back")
    print("   Now hide every token except the last. Its result is:")
    mlp = lambda v: engine.mlp(v, f"{name}.mlp")[-1]
    print(f"   from the MLP:       {compare(mlp(normed_h), mlp(normed_h[-1:]))}")
    look = lambda v: engine.attention(v, f"{name}.self_attn")[-1]
    print(f"   from attention:     {compare(look(normed), look(normed[-1:]))}")

    print("\n3. Position: does word order matter?")
    print("   Compare 'dog bites man today' with 'man bites dog today'")
    rope = engine.rope
    for label, setting in (("with position", rope), ("without position", lambda x: x)):
        engine.rope = setting
        ends = []
        for text in (" dog bites man today", " man bites dog today"):
            first = engine.norm(vectors_at(engine, tok.encode(text).ids, 0), "model.layers.0.input_layernorm")
            ends.append(engine.attention(first, "model.layers.0.self_attn")[-1])
        print(f"   {label:18} 'today' comes out {compare(*ends)}")
    engine.rope = rope

    print(f"\n4. All {engine.c['num_hidden_layers']} layers: watching an answer form")
    print(f"   {args.question!r}")
    x = vectors_at(engine, tok.encode(args.question).ids, 0)
    for i in range(engine.c["num_hidden_layers"]):
        x = run_layer(engine, x, i)
        size = mx.sqrt(mx.mean(x[-1] ** 2)).item()
        early = engine.linear(engine.norm(x[-1:], "model.norm"), "model.embed_tokens")[0]
        text, percent = top(early, tok, 1)[0]
        print(f"   layer {i:>2}  best guess {text:12} {percent:5.1f}%   vector size {size:5.1f}")


if __name__ == "__main__":
    main()

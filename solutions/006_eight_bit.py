"""Solution 006: 8-bit weights. Nearly as good as the original, at half the size of 16-bit.
"""

import mlx.core as mx

LOSSY = True
BITS, GROUP = 8, 64  # each group of 64 weights shares a scale and an offset


class Engine:
    def __init__(self, config, weights):
        self.c = config
        self.w = {name: w.astype(mx.bfloat16) for name, w in weights.items()}
        for name, w in self.w.items():
            if w.ndim == 2:  # the tables; the norms' gains are tiny, so leave them
                self.w[name] = mx.quantize(w, group_size=GROUP, bits=BITS)
        mx.eval(self.w)

    # --- building blocks ---------------------------------------------------

    def linear(self, x, name):
        w, scales, biases = self.w[name + ".weight"]
        return mx.quantized_matmul(x, w, scales, biases, transpose=True, group_size=GROUP, bits=BITS)

    def norm(self, x, name):
        """RMSNorm: rescale each vector to unit average size, then by a learned gain."""
        mean_square = mx.mean(x * x, axis=-1, keepdims=True)
        return x / mx.sqrt(mean_square + self.c["rms_norm_eps"]) * self.w[name + ".weight"]

    def rope(self, x, start):
        """Rotary position embedding: rotate pairs of numbers by an angle set by position."""
        length, dim = x.shape[-2], x.shape[-1]
        freqs = self.c["rope_theta"] ** (-mx.arange(0, dim, 2, dtype=mx.float32) / dim)
        angles = mx.arange(start, start + length, dtype=mx.float32)[:, None] * freqs
        cos, sin = mx.cos(angles).astype(x.dtype), mx.sin(angles).astype(x.dtype)
        a, b = x[..., : dim // 2], x[..., dim // 2 :]
        return mx.concatenate([a * cos - b * sin, a * sin + b * cos], axis=-1)

    # --- the two halves of a layer -----------------------------------------

    def attention(self, x, name, cache):
        """Each token looks back over earlier tokens and mixes in what is relevant."""
        length = x.shape[0]
        start = cache[name][0].shape[1] if name in cache else 0  # tokens already seen
        heads, kv_heads = self.c["num_attention_heads"], self.c["num_key_value_heads"]
        head_dim = self.c["head_dim"]

        # Project, then split into heads: (heads, length, head_dim)
        q = self.linear(x, f"{name}.q_proj").reshape(length, heads, head_dim)
        k = self.linear(x, f"{name}.k_proj").reshape(length, kv_heads, head_dim)
        v = self.linear(x, f"{name}.v_proj").reshape(length, kv_heads, head_dim)
        q = self.rope(self.norm(q, f"{name}.q_norm").transpose(1, 0, 2), start)
        k = self.rope(self.norm(k, f"{name}.k_norm").transpose(1, 0, 2), start)
        v = v.transpose(1, 0, 2)

        # Add the new keys and values to the ones we saved earlier
        if start:
            k = mx.concatenate([cache[name][0], k], axis=1)
            v = mx.concatenate([cache[name][1], v], axis=1)
        cache[name] = (k, v)

        # Qwen3 has fewer key/value heads than query heads, so share each one
        k = mx.repeat(k, heads // kv_heads, axis=0)
        v = mx.repeat(v, heads // kv_heads, axis=0)

        scores = q @ k.transpose(0, 2, 1) / head_dim**0.5
        future = mx.triu(mx.full((length, start + length), -mx.inf, dtype=x.dtype), k=start + 1)  # no peeking ahead
        mixed = mx.softmax(scores + future, axis=-1) @ v
        return self.linear(mixed.transpose(1, 0, 2).reshape(length, -1), f"{name}.o_proj")

    def mlp(self, x, name):
        """Process each token on its own (SwiGLU)."""
        gate = self.linear(x, f"{name}.gate_proj")
        gate = gate * mx.sigmoid(gate)
        return self.linear(gate * self.linear(x, f"{name}.up_proj"), f"{name}.down_proj")

    # --- the whole model ---------------------------------------------------

    def logits(self, ids, last_only=False, cache=None):
        """Score every vocabulary entry as the next token, at every position."""
        cache = {} if cache is None else cache
        rows = [part[mx.array(ids)] for part in self.w["model.embed_tokens.weight"]]
        x = mx.dequantize(*rows, group_size=GROUP, bits=BITS)
        for i in range(self.c["num_hidden_layers"]):
            layer = f"model.layers.{i}"
            x = x + self.attention(self.norm(x, f"{layer}.input_layernorm"), f"{layer}.self_attn", cache)
            x = x + self.mlp(self.norm(x, f"{layer}.post_attention_layernorm"), f"{layer}.mlp")
        if last_only:
            x = x[-1:]
        x = self.norm(x, "model.norm")
        head = "model.embed_tokens" if self.c["tie_word_embeddings"] else "lm_head"
        return self.linear(x, head)

    def generate(self, ids, n):
        """Yield n tokens, always taking the most likely one."""
        cache = {}
        for _ in range(n):
            token = mx.argmax(self.logits(ids, last_only=True, cache=cache)[-1]).item()
            ids = [token]  # everything before this is in the cache
            yield token

"""Solution 013: solution 011 with our own matrix multiply instead of MLX's.
"""

import mlx.core as mx

from solutions.kernels import step4d_accelerators

LOSSY = True


class Engine:
    def __init__(self, config, weights):
        self.c = config
        self.w = {name: w.astype(mx.bfloat16) for name, w in weights.items()}
        mx.eval(self.w)

    # --- building blocks ---------------------------------------------------

    def linear(self, x, name):
        return step4d_accelerators.linear(x, self.w[name + ".weight"])

    def norm(self, x, name):
        """RMSNorm: rescale each vector to unit average size, then by a learned gain."""
        return mx.fast.rms_norm(x, self.w[name + ".weight"], self.c["rms_norm_eps"])

    def rope(self, x, start):
        """Rotary position embedding: rotate pairs of numbers by an angle set by position."""
        return mx.fast.rope(
            x[None], x.shape[-1], traditional=False, base=self.c["rope_theta"], scale=1.0, offset=start
        )[0]

    # --- the two halves of a layer -----------------------------------------

    def attention(self, x, name, cache):
        """Each token looks back over earlier tokens and mixes in what is relevant."""
        length = x.shape[0]
        start = cache[name][2] if name in cache else 0  # tokens already seen
        heads, kv_heads = self.c["num_attention_heads"], self.c["num_key_value_heads"]
        head_dim = self.c["head_dim"]

        # Project, then split into heads: (heads, length, head_dim)
        q = self.linear(x, f"{name}.q_proj").reshape(length, heads, head_dim)
        k = self.linear(x, f"{name}.k_proj").reshape(length, kv_heads, head_dim)
        v = self.linear(x, f"{name}.v_proj").reshape(length, kv_heads, head_dim)
        q = self.rope(self.norm(q, f"{name}.q_norm").transpose(1, 0, 2), start)
        k = self.rope(self.norm(k, f"{name}.k_norm").transpose(1, 0, 2), start)
        v = v.transpose(1, 0, 2)

        # Write the new keys and values into empty space, making more only when it runs out
        end = start + length
        saved_k, saved_v, _ = cache.get(name, (k[:, :0], v[:, :0], 0))
        if end > saved_k.shape[1]:
            room = mx.zeros((kv_heads, end - start + 256, head_dim), k.dtype)
            saved_k = mx.concatenate([saved_k[:, :start], room], axis=1)
            saved_v = mx.concatenate([saved_v[:, :start], room], axis=1)
        saved_k[:, start:end] = k
        saved_v[:, start:end] = v
        cache[name] = (saved_k, saved_v, end)
        k, v = saved_k[:, :end], saved_v[:, :end]

        # Shares key/value heads, compares, hides the future and mixes, all in one GPU kernel
        mixed = mx.fast.scaled_dot_product_attention(
            q[None], k[None], v[None], scale=head_dim**-0.5, mask="causal" if length > 1 else None
        )[0]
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
        x = self.w["model.embed_tokens.weight"][mx.array(ids)]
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

        def start(ids):
            token = mx.argmax(self.logits(ids, last_only=True, cache=cache)[-1], keepdims=True)
            mx.async_eval(token)  # the GPU starts now, and we carry on without waiting
            return token

        token = start(ids)
        for i in range(n):
            following = start(token) if i < n - 1 else None
            yield token.item()  # only now do we wait
            token = following

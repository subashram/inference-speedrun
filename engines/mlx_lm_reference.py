"""The finish line: Apple's mlx-lm running the same 32-bit weights.

Not an attempt, just a target. It shows what a mature engine gets from the same
model on the same Mac. Try not to read its source until you have had a go.
"""

import mlx.core as mx
from mlx_lm.generate import generate_step
from mlx_lm.models.qwen3 import Model, ModelArgs

LOSSY = False


class Engine:
    dtype = mx.float32

    def __init__(self, config, weights):
        self.model = Model(ModelArgs.from_dict(config))
        weights = self.model.sanitize(dict(weights))
        self.model.load_weights([(k, w.astype(self.dtype)) for k, w in weights.items()])
        mx.eval(self.model.parameters())

    def logits(self, ids):
        return self.model(mx.array(ids)[None])[0]

    def generate(self, ids, n):
        for token, _ in generate_step(mx.array(ids), self.model, max_tokens=n):
            yield int(token)

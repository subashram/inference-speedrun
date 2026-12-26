"""Step 2: MLX. Nearly the same code, now on the GPU, in 16-bit.

MLX is lazy: the loop below only writes down what to do. Nothing is computed
until mx.eval, which sends all eight layers to the GPU together.
"""

import mlx.core as mx


class Mlp:
    def __init__(self, weights, x, variant=None):
        self.weights = [{k: mx.array(v).astype(mx.float16) for k, v in w.items()} for w in weights]
        self.x = mx.array(x).astype(mx.float16)
        mx.eval(self.weights, self.x)

    def linear(self, x, weight):
        return x @ weight.T

    def run(self):
        x = self.x + 0  # a new array each time, so MLX cannot reuse the last answer
        for w in self.weights:
            gate = self.linear(x, w["gate"])
            gate = gate * mx.sigmoid(gate)
            x = x + self.linear(gate * self.linear(x, w["up"]), w["down"])
        mx.eval(x)
        return x

"""The job every version does: eight Qwen3 MLP steps in a row.

    for each layer:  x = x + down(silu(gate(x)) * up(x))

Eight, because timing one alone mostly measures the cost of starting a GPU job.
The sizes are Qwen3-0.6B's. The weights are random, which does not affect speed.
The real model also normalizes x before each step. We leave that out, and shrink the
"down" weights instead so that the numbers stay small enough for 16-bit.
"""

import numpy as np

DIM, HIDDEN, LAYERS = 1024, 3072, 8


def make_weights(layers=LAYERS, dim=DIM, hidden=HIDDEN):
    rng = np.random.default_rng(0)
    shapes = {"gate": (hidden, dim), "up": (hidden, dim), "down": (dim, hidden)}
    scale = {"gate": 1.0, "up": 1.0, "down": 0.25}
    return [
        {
            name: rng.standard_normal(s, np.float32) * np.float32(scale[name] * s[1] ** -0.5)
            for name, s in shapes.items()
        }
        for _ in range(layers)
    ]


def make_input(tokens, dim=DIM):
    return np.random.default_rng(1).standard_normal((tokens, dim), np.float32)

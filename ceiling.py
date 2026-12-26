"""Estimate the fastest this Mac could possibly write, before optimizing anything.

To write one token, the chip must read every weight from memory once. So:

    best tokens per second = memory bandwidth / size of the weights

Speculative decoding gets past this by checking several tokens per read.
"""

from math import prod
from time import perf_counter

import mlx.core as mx

from common import QWEN3_0_6B, random_weights, save

SIZE = 4 * 2**30  # large enough that caches do not help

block = mx.ones((SIZE // 4,), dtype=mx.float32)
mx.eval(block)
times = []
for _ in range(8):
    start = perf_counter()
    mx.eval(mx.max(block))
    times.append(perf_counter() - start)
bandwidth = SIZE / min(times)

# Shapes only: MLX is lazy, so these arrays are never actually filled in.
count = sum(prod(w.shape) for w in random_weights(QWEN3_0_6B).values())

lines = [f"Measured GPU read bandwidth: {bandwidth / 1e9:.0f} GB/s",
         f"Qwen3-0.6B weights:          {count / 1e6:.0f} million", "",
         "Format        Size      Best case"]
# MLX 4-bit stores two 16-bit numbers for every 64 weights: 4.5 bits each.
for name, bits in (("32-bit", 32), ("16-bit", 16), ("8-bit", 8.5), ("4-bit", 4.5)):
    size = count * bits / 8
    lines.append(f"{name:8} {size / 1e9:6.2f} GB {bandwidth / size:8.0f} tok/s")
print("\n".join(lines))
save("ceiling", None, "\n".join(lines))

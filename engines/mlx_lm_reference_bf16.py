"""The same mlx-lm reference with BF16 weights to match 011_all_together."""

import mlx.core as mx

from engines.mlx_lm_reference import Engine as FP32Engine

LOSSY = True


class Engine(FP32Engine):
    dtype = mx.bfloat16

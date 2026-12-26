"""Step 1: NumPy. Just the math, on the CPU, in 32-bit.

This is the answer key for every other version. NumPy hands the matrix multiply
(@) to Apple's Accelerate library, so this is well-tuned CPU code, not a slow loop.
"""

import numpy as np


class Mlp:
    def __init__(self, weights, x, variant=None):
        self.weights, self.x = weights, x

    def run(self):
        x = self.x
        for w in self.weights:
            gate = x @ w["gate"].T
            gate = gate / (1 + np.exp(-gate))  # SiLU
            x = x + (gate * (x @ w["up"].T)) @ w["down"].T
        return x

"""Split one job between the GPU and the Neural Engine, and see if it helps.

    uv run -m layers.share --neural 256 --predict 1.2

The job is the same eight MLP steps on 2,048 tokens. The Neural Engine takes the
first --neural tokens and the GPU takes the rest, at the same time. --predict is
your guess for the speedup over the GPU alone, when they meet after every step.
"""

import argparse
import os
import random
from concurrent.futures import ThreadPoolExecutor
from statistics import median

os.environ.setdefault("TQDM_DISABLE", "1")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")

import common  # noqa: E402
import mlx.core as mx  # noqa: E402
import numpy as np  # noqa: E402

from layers import shared, step2_mlx, step5_coreml  # noqa: E402
from layers.compare import MANY, ROUNDS, TOLERANCE, error, turn  # noqa: E402


class AtOnce:
    """Each chip runs all the steps on its own tokens. They meet once, at the end."""

    def __init__(self, weights, x, neural):
        self.pool = ThreadPoolExecutor(1)
        self.neural = step5_coreml.Mlp(weights, x[:neural], "neural")
        self.gpu = step2_mlx.Mlp(weights, x[neural:])

    def run(self):
        waiting = self.pool.submit(self.neural.run)  # starts now, on another thread
        rest = self.gpu.run()
        # Core ML hands back 32-bit numbers. Left alone, they'd turn the whole answer 32-bit.
        mine = mx.array(waiting.result()).astype(mx.float16)
        return mx.concatenate([mine, rest])


class Stopping:
    """The GPU alone, but waiting for each step to finish before starting the next."""

    def __init__(self, weights, x):
        self.x = mx.array(x).astype(mx.float16)
        self.steps = [step2_mlx.Mlp([w], x[:1]) for w in weights]

    def run(self):
        x = self.x
        for step in self.steps:
            step.x = x
            x = step.run()
        return x


class EveryStep:
    """They meet after every step, as a real model must: attention needs all the tokens."""

    def __init__(self, weights, x, neural):
        self.x = mx.array(x).astype(mx.float16)
        self.count = neural
        self.steps = [AtOnce([w], x, neural) for w in weights]

    def run(self):
        x = self.x
        for step in self.steps:
            mx.eval(x)
            step.neural.x = {"x": np.array(x[: self.count]).T[None, :, None, :]}
            step.gpu.x = x[self.count :]
            x = step.run()
        mx.eval(x)
        return x


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--neural", type=int, required=True, help="tokens for the Neural Engine")
    parser.add_argument("--predict", type=float, required=True, help="speedup you expect")
    args = parser.parse_args()
    if not 0 < args.neural < MANY:
        parser.error(f"--neural must be between 1 and {MANY - 1}")

    weights, x = shared.make_weights(), shared.make_input(MANY)
    once = AtOnce(weights, x, args.neural)
    jobs = {
        "GPU alone, all the tokens": step2_mlx.Mlp(weights, x),
        "GPU alone, stopping after every step": Stopping(weights, x),
        "GPU, only its share": once.gpu,
        "Neural Engine, only its share": once.neural,
        "Together, meeting once at the end": once,
        "Together, meeting after every step": EveryStep(weights, x, args.neural),
    }
    alone, *_, every = jobs
    turns = {name: [] for name in jobs}
    order = list(jobs)
    for i in range(ROUNDS):
        random.Random(i).shuffle(order)
        for name in order:
            turns[name].append(median(turn(jobs[name])) * 1e3)

    lines = [f"{common.chip()}, {shared.LAYERS} MLP steps on {MANY:,} tokens, "
             f"{args.neural:,} of them on the Neural Engine", ""]
    for name, times in turns.items():
        lines.append(f"{name:36}{median(times):6.2f} ms  ({min(times):.2f}-{max(times):.2f})")
    speedup = median(turns[alone]) / median(turns[every])
    overlap = max(min(turns[alone]), min(turns[every])) <= min(max(turns[alone]), max(turns[every]))
    lines += ["", f"Predicted:  {args.predict:.2f}x",
              f"Measured:   {speedup:.2f}x" + ("  (too close to call)" if overlap else "")]
    truth = jobs[alone].run()
    truth = np.array(truth, np.float32)
    wrong = [n for n in (list(jobs)[4], every) if error(jobs[n].run(), truth) > TOLERANCE]
    lines.append(f"Answers:    {'WRONG: ' + ', '.join(wrong) if wrong else 'ok'}")
    output = "\n".join(lines)
    print(output)
    common.save("share", args, output)


if __name__ == "__main__":
    main()

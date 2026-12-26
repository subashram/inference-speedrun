"""How much of each layer's time is the layer itself, and not the math?

    uv run -m layers.overhead --predict 20

We shrink the matrices until there is almost no math left. Whatever time remains is
overhead: describing the job, handing it over, starting it and hearing back.
"Up to" means the smallest job Core ML would run there still had some math in it.
--predict is your guess for MLX: what percentage of its time for 1 token is overhead?
"""

import argparse
import random
import shutil
import subprocess
import tempfile
from statistics import median
from time import perf_counter

import common
import mlx.core as mx

from layers import shared
from layers.compare import MANY, ONE, ROUNDS, turn, versions

# (dim, hidden, tokens), smallest first. Core ML moves small jobs to the CPU whatever
# you ask for, so for each version we use only the ones that ran where they should.
TINY = [(64, 64, 1), (256, 256, 64), (512, 512, 1), (1024, 1024, 1)]
WANTED = {"coreml-cpu": "CPU", "coreml-gpu": "GPU", "coreml-neural": "Neural Engine"}
JOBS = shared.LAYERS * 7  # each MLP step is 3 matrix multiplies and 4 small steps


def tiny_jobs(name, module, variant):
    for dim, hidden, tokens in TINY:
        weights = shared.make_weights(dim=dim, hidden=hidden)
        engine = module.Mlp(weights, shared.make_input(tokens, dim), variant)
        if name not in WANTED:
            yield engine, False
            return
        if set(engine.devices()) == {WANTED[name]}:
            yield engine, (dim, hidden, tokens) != TINY[0]


def bare_metal():
    """Time for 1 tiny GPU job, and for JOBS of them, without Python or MLX."""
    if not shutil.which("swiftc"):
        return None
    with tempfile.TemporaryDirectory() as folder:
        program = f"{folder}/bare_metal"
        source = common.ROOT / "layers" / "bare_metal.swift"
        subprocess.run(["swiftc", "-O", str(source), "-o", program], check=True)
        output = subprocess.run([program, "1", str(JOBS)], check=True, capture_output=True, text=True)
    return [float(line) for line in output.stdout.split()]


class OneJob:
    """The smallest useful thing MLX can ask the GPU to do."""

    def __init__(self):
        self.x = mx.zeros(32)
        mx.eval(self.x)

    def run(self):
        mx.eval(self.x + 1)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--predict", type=float, required=True, help="MLX overhead, 1 token, in %%")
    args = parser.parse_args()

    weights = shared.make_weights()
    ready, up_to, engines = {}, {}, {"one job": OneJob()}
    for name, (module, variant) in versions().items():
        start = perf_counter()
        engines[name, ONE] = module.Mlp(weights, shared.make_input(ONE), variant)
        engines[name, ONE].run()
        ready[name] = (perf_counter() - start) * 1e3
        engines[name, MANY] = module.Mlp(weights, shared.make_input(MANY), variant)
        for i, (engine, has_math) in enumerate(tiny_jobs(name, module, variant)):
            engines[name, "tiny", i] = engine
            up_to[name] = up_to.get(name, True) and has_math

    turns = {key: [] for key in engines}
    order = list(engines)
    for i in range(ROUNDS):
        random.Random(i).shuffle(order)
        for key in order:
            turns[key].append(median(turn(engines[key])) * 1e3)
    times = {key: median(values) for key, values in turns.items()}

    lines = [f"{common.chip()}, {shared.LAYERS} MLP steps", "",
             f"{'':14}{'Getting':>8}{'':16}{'1 token':>13}{'':14}{'2,048 tokens':>14}",
             f"{'':14}{'ready':>8}{'Overhead':>16}{'Total':>13}{'Overhead':>14}{'Total':>14}{'Overhead':>13}"]
    shares = {}
    for name in ready:
        tiny = [t for key, t in times.items() if key[:2] == (name, "tiny")]
        if not tiny:
            lines.append(f"{name:14}{ready[name]:>5.0f} ms   Core ML would not run a small job there")
            continue
        cost = min(tiny)
        shares[name] = [min(100.0, 100 * cost / times[name, tokens]) for tokens in (ONE, MANY)]
        most = "up to " if up_to[name] else ""
        one, many = ("<1%" if s < 1 else f"{most}{s:.0f}%" for s in shares[name])
        cost = f"{most}{cost:.2f} ms"
        lines.append(f"{name:14}{ready[name]:>5.0f} ms{cost:>16}{times[name, ONE]:>10.2f} ms{one:>14}"
                     f"{times[name, MANY]:>11.1f} ms{many:>13}")

    bare = bare_metal()
    lines += ["", f"{'Tiny GPU jobs':28}{'1 job':>10}{JOBS:>7} jobs"]
    if bare:
        lines.append(f"{'Metal alone, no Python':28}{bare[0]:>7.2f} ms{bare[1]:>9.2f} ms")
    one, several = times["one job"], times["mlx", "tiny", 0]
    lines.append(f"{'Through MLX':28}{one:>7.2f} ms{several:>9.2f} ms")
    lines += ["", f"MLX, 1 token: you predicted {args.predict:.0f}% overhead, "
                  f"measured {shares['mlx'][0]:.0f}%."]
    output = "\n".join(lines)
    print(output)
    common.save("overhead", args, output)


if __name__ == "__main__":
    main()

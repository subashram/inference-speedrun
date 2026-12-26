"""Show where an engine spends its time.

    uv run -m tune.where 000_baseline
    uv run -m tune.where 003_sixteen_bit --types    show the kind of numbers going in and out
"""

import argparse
import io
from time import perf_counter

import mlx.core as mx

from common import engine_module, load_model, save

PARTS = {
    "linear": "Weight tables in the layers", "scoring": "Scoring the vocabulary",
    "norm": "Norms", "rope": "Position (rope)",
    "attention": "Comparing tokens (rest of attention)", "mlp": "Rest of the MLP",
}


class Stopwatch:
    """Wrap an engine's methods, so that each finishes its work before the next begins.

    MLX is lazy: without this, all the work would happen at the end, in one lump. Stopping
    after each step costs time, so read the shares and not the exact milliseconds.
    """

    def __init__(self, engine):
        self.spent = dict.fromkeys(PARTS, 0.0)
        self.inner = []  # time spent in methods called by the one we're timing
        for name in ("linear", "norm", "rope", "attention", "mlp"):
            setattr(engine, name, self.wrap(name, getattr(engine, name)))

    def wrap(self, name, method):
        def timed(x, *rest):
            mx.eval(x)
            start = perf_counter()
            self.inner.append(0.0)
            out = method(x, *rest)
            mx.eval(out)
            total = perf_counter() - start
            part = "scoring" if name == "linear" and rest[0] in ("model.embed_tokens", "lm_head") else name
            self.spent[part] += total - self.inner.pop()
            if self.inner:
                self.inner[-1] += total
            return out
        return timed


def count_steps(array):
    """How many operations MLX has written down but not done yet."""
    drawing = io.StringIO()
    mx.export_to_dot(drawing, array)
    return drawing.getvalue().count("shape=rectangle")


def reading(name, ids):
    engine = engine_module(name).Engine(*load_model())
    watch = Stopwatch(engine)
    next(engine.generate(ids, 1))  # the first time is slow while kernels compile
    watch.spent = dict.fromkeys(PARTS, 0.0)
    for _ in range(3):
        next(engine.generate(ids, 1))
    total = sum(watch.spent.values())
    lines = [f"Reading {len(ids):,} tokens, by part"]
    for part, seconds in sorted(watch.spent.items(), key=lambda item: -item[1]):
        lines.append(f"  {PARTS[part]:38}{seconds / total:>5.0%}")
    return lines


def writing(name, ids):
    engine = engine_module(name).Engine(*load_model())
    build, steps = [], []
    logits = engine.logits

    def timed(*args, **kwargs):
        start = perf_counter()
        out = logits(*args, **kwargs)
        build.append(perf_counter() - start)
        if counting:
            steps.append(count_steps(out))
        return out

    engine.logits = timed
    counting = True
    list(engine.generate(ids, 4))
    counting = False
    list(engine.generate(ids, 16))
    build.clear()
    times = []
    start = perf_counter()
    for _ in engine.generate(ids, 65):
        times.append(perf_counter() - start)
    each = (times[-1] - times[0]) / 64 * 1000
    # `steps` ends with the last token written, when only one new token was read
    python = sum(build[1:]) / len(build[1:]) * 1000
    return ["", "Writing one token, after a short prompt",
            f"  From one token to the next            {each:>5.1f} ms, or {1000 / each:.0f} tokens per second",
            f"  Python describing the work            {python:>5.1f} ms",
            f"  Separate operations in that work      {steps[-1]:>5,}"]


def types(name):
    engine = engine_module(name).Engine(*load_model())
    lines = ["Number types, the first time each part runs"]
    seen = set()

    def wrap(part, method):
        def noted(x, *rest):
            out = method(x, *rest)
            if part not in seen:
                seen.add(part)
                kinds = [str(a.dtype).removeprefix("mlx.core.") for a in (x, out)]
                lines.append(f"  {part:12}{kinds[0]:>9} in  {kinds[1]:>9} out")
            return out
        return noted

    for part in ("linear", "norm", "rope", "attention", "mlp"):
        setattr(engine, part, wrap(part, getattr(engine, part)))
    engine.logits([1, 2, 3])
    return lines


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("engine")
    parser.add_argument("--types", action="store_true")
    args = parser.parse_args()
    ids = [1000 + i * 37 % 50_000 for i in range(2048)]
    output = "\n".join(types(args.engine) if args.types
                       else reading(args.engine, ids) + writing(args.engine, ids[:32]))
    print(output)
    save("where", args, output)

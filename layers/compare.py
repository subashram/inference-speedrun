"""Run the same job at every layer: check the answers, then time them.

    uv run -m layers.compare --one numpy --many mlx

--one and --many are your guesses for the fastest version with 1 token (writing)
and with 2,048 tokens (reading a prompt). Any new layers/step*.py joins in.
Add --only to time just a few, and --solutions to include ours from solutions/kernels.
"""

import argparse
import datetime
import importlib
import json
import os
import random
from statistics import median
from time import perf_counter

os.environ.setdefault("TQDM_DISABLE", "1")  # hide Core ML's progress bars
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")

import common  # noqa: E402  (sets MLX_ENABLE_TF32 before MLX starts)
import numpy as np  # noqa: E402

from layers import shared  # noqa: E402

ONE, MANY = 1, 2048
TOLERANCE = 0.01  # 16-bit versions may differ from 32-bit NumPy by up to 1%
ROUNDS = 5  # each round times every version once, in a shuffled order
SECONDS_PER_TURN = 0.2


def versions(solutions=False):
    """Every version, as {name: (module, variant)}. step3_metal.py is 'metal'."""
    found = {}
    folders = ["layers", "solutions/kernels"] if solutions else ["layers"]
    for path in [p for f in folders for p in sorted((common.ROOT / f).glob("step*.py"))]:
        name = path.stem.split("_", 1)[1]
        parts = path.relative_to(common.ROOT).with_suffix("").parts
        module = importlib.import_module(".".join(parts))
        for variant in getattr(module, "VARIANTS", [None]):
            found[f"{name}-{variant}" if variant else name] = (module, variant)
    return found


def error(result, truth):
    """Size of the difference, as a fraction of the size of the right answer."""
    return float(np.linalg.norm(np.array(result, np.float32) - truth) / np.linalg.norm(truth))


def turn(engine):
    """Run repeatedly for a moment and return the time of each run."""
    engine.run()  # wake the hardware up, untimed
    times, end = [], perf_counter() + SECONDS_PER_TURN
    while not times or perf_counter() < end:
        start = perf_counter()
        engine.run()
        times.append(perf_counter() - start)
    return times


def measure(weights, tokens, chosen):
    x = shared.make_input(tokens)
    engines = {n: m.Mlp(weights, x, v) for n, (m, v) in chosen.items()}
    truth = versions()["numpy"][0].Mlp(weights, x).run()
    turns = {name: [] for name in engines}
    order = list(engines)
    for i in range(ROUNDS):
        random.Random(i).shuffle(order)
        for name in order:
            turns[name].append(median(turn(engines[name])))
    return {
        name: {
            "ms": median(turns[name]) * 1e3,
            "range_ms": [min(turns[name]) * 1e3, max(turns[name]) * 1e3],
            "error": error(engine.run(), truth),
            "devices": engine.devices() if hasattr(engine, "devices") else None,
        }
        for name, engine in engines.items()
    }


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--one", required=True, help="fastest with 1 token?")
    parser.add_argument("--many", required=True, help="fastest with 2,048?")
    parser.add_argument("--only", nargs="+", metavar="NAME", help="time just these")
    parser.add_argument("--solutions", action="store_true", help="include our step 4 kernels")
    args = parser.parse_args()
    found = versions(args.solutions)
    names = args.only or list(found)
    for name in [*names, args.one, args.many]:
        if name not in found:
            parser.error(f"there is no {name}. Choose from: {', '.join(found)}")
    if not {args.one, args.many} <= set(names):
        parser.error("your guesses must be among the versions in --only")

    weights = shared.make_weights()
    chosen = {name: found[name] for name in names}
    results = {tokens: measure(weights, tokens, chosen) for tokens in (ONE, MANY)}

    lines = [f"{common.chip()}, {shared.LAYERS} MLP steps, median time (lowest to highest turn)", ""]
    lines.append(f"{'':16}{'1 token':>24}{'2,048 tokens':>28}   Answer  Core ML ran on")
    for name in names:
        one, many = results[ONE][name], results[MANY][name]
        cells = [f"{r['ms']:.2f} ms ({r['range_ms'][0]:.2f}-{r['range_ms'][1]:.2f})"
                 for r in (one, many)]
        ok = max(one["error"], many["error"]) <= TOLERANCE  # also False for "not a number"
        where = " / ".join(sorted({*(one["devices"] or {}), *(many["devices"] or {})}))
        lines.append(f"{name:16}{cells[0]:>24}{cells[1]:>28}   {'ok' if ok else 'WRONG':6}  {where}")

    lines.append("")
    for tokens, guess in ((ONE, args.one), (MANY, args.many)):
        right = {n: r for n, r in results[tokens].items() if r["error"] <= TOLERANCE}
        ranked = sorted(right, key=lambda n: right[n]["ms"])
        best = right[ranked[0]]
        ties = [n for n in ranked[1:] if right[n]["range_ms"][0] <= best["range_ms"][1]]
        close = f", too close to call with {', '.join(ties)}" if ties else ""
        verdict = "right" if guess == ranked[0] else "a tie" if guess in ties else "wrong"
        lines.append(f"{tokens:>5} token(s): fastest was {ranked[0]}{close}. "
                     f"You guessed {guess}: {verdict}.")

    output = "\n".join(lines)
    print(f"\n{output}")
    common.save("layers", args, output)

    record = {"date": datetime.date.today().isoformat(), "chip": common.chip(),
              "guesses": vars(args), "results": results}
    with (common.ROOT / "results" / "layers.jsonl").open("a") as f:
        f.write(json.dumps(record) + "\n")
    print("\nSaved to results/layers.jsonl.")


if __name__ == "__main__":
    main()

"""Time an engine against another, and check that it still gives the right answer.

    uv run bench.py 001_last_logits --predict 1.35

Runs each engine in its own process, in A B B A order, so that a Mac warming up
or slowing down does not favour either one. The clock is the total time for two
jobs: a short chat and a question about a long document.
"""

import argparse
import datetime
import hashlib
import json
import os
import random
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path
from statistics import median
from tempfile import NamedTemporaryFile
from time import perf_counter

import mlx.core as mx

from common import BASELINE, MODEL_DIR, ROOT, chat, chip, engine_module, load_model, tokenizer

CHAT_TOKENS, DOCUMENT_TOKENS = 32, 16
REPEATS = 2  # per process, and each engine gets two processes
MAX_LOSS_RISE = 0.01  # a lossy engine may score up to 1% worse on real text


def jobs(use_random):
    """The two prompts, as (name, token ids, tokens to generate)."""
    if use_random:
        rng = random.Random(0)
        ids = [rng.randrange(1000, 150_000) for _ in range(2080)]
        return [("chat", ids[:32], CHAT_TOKENS), ("document", ids[32:], DOCUMENT_TOKENS)]
    shelves = "\n".join(
        f"Shelf {i:03d} holds {i * 7 % 40 + 1} boxes of {('tea', 'rope', 'lamps', 'paper')[i % 4]}."
        for i in range(150)
    )
    tok = tokenizer()
    question = "Explain, step by step, how a bicycle stays upright."
    document = f"{shelves}\n\nSummarise what this warehouse stores, in a few sentences."
    return [
        ("chat", tok.encode(chat(question)).ids, CHAT_TOKENS),
        ("document", tok.encode(chat(document)).ids, DOCUMENT_TOKENS),
    ]


def text_loss(engine):
    """How surprised the model is by ordinary writing. Lower is better."""
    ids = tokenizer().encode((ROOT / "prompts" / "quality.txt").read_text()).ids
    logits = engine.logits(ids[:-1]).astype(mx.float32)
    logprobs = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
    return -mx.take_along_axis(logprobs, mx.array(ids[1:])[:, None], axis=-1).mean().item()


def worker(name, use_random):
    """Load one engine, warm it up, time it, print the results as JSON."""
    engine = engine_module(name).Engine(*load_model(use_random))
    work = jobs(use_random)
    for _, ids, _ in work:
        list(engine.generate(ids, 2))
    mx.reset_peak_memory()
    runs = []
    for _ in range(REPEATS):
        run = {}
        for job, ids, n in work:
            start = perf_counter()
            tokens, times = [], []
            for token in engine.generate(ids, n):
                times.append(perf_counter() - start)
                tokens.append(token)
            if len(tokens) != n:
                raise SystemExit(f"{name} wrote {len(tokens)} tokens for {job}, expected {n}")
            run[job] = {
                "prompt_tokens": len(ids),
                "seconds": times[-1],
                "first_token": times[0],
                "tokens_per_second": (n - 1) / (times[-1] - times[0]),
                "tokens": tokens,
            }
        runs.append(run)
    peak = mx.get_peak_memory() / 1e9
    print(json.dumps({
        "runs": runs,
        "peak_gb": peak,
        "loss": None if use_random else text_loss(engine),
    }))


def launch(name, use_random):
    command = [sys.executable, __file__, name, "--worker"] + ["--random"] * use_random
    done = subprocess.run(command, stdout=subprocess.PIPE, text=True)
    if done.returncode:
        raise SystemExit(f"{name} failed, see the error above.")
    return json.loads(done.stdout.splitlines()[-1])


def summarise(launches):
    runs = [run for launch in launches for run in launch["runs"]]
    clocks = [run["chat"]["seconds"] + run["document"]["seconds"] for run in runs]
    pick = lambda job, key: median(run[job][key] for run in runs)
    return {
        "clock": median(clocks),
        "clock_range": [min(clocks), max(clocks)],
        "chat_tps": pick("chat", "tokens_per_second"),
        "document_tps": pick("document", "tokens_per_second"),
        "document_first_token": pick("document", "first_token"),
        "document_prompt_tokens": runs[0]["document"]["prompt_tokens"],
        "peak_gb": max(launch["peak_gb"] for launch in launches),
        "loss": launches[0]["loss"],
        "tokens": {job: runs[0][job]["tokens"] for job in ("chat", "document")},
        "repeatable": all(
            run[job]["tokens"] == runs[0][job]["tokens"] for run in runs for job in run
        ),
    }


def baseline_cache_key(use_random):
    """Fingerprint the inputs shared by the baseline workers and their caller."""
    paths = [ROOT / "engines" / f"{BASELINE}.py", ROOT / "common.py", ROOT / "bench.py"]
    if not use_random:
        # The tokenizer affects both the generation prompts and the text-loss target.
        paths.extend([MODEL_DIR / "config.json", MODEL_DIR / "model.safetensors",
                      MODEL_DIR / "tokenizer.json", ROOT / "prompts" / "quality.txt"])
    files = {}
    for path in paths:
        with path.open("rb") as f:
            files[path.name] = hashlib.file_digest(f, "sha256").hexdigest()
    inputs = {
        "version": 1,
        "random": use_random,
        "jobs": jobs(use_random),
        "chip": chip(),
        "mlx": mx.__version__,
        "tf32": os.environ["MLX_ENABLE_TF32"],
        "files": files,
    }
    if not use_random:
        inputs["tokenizers"] = version("tokenizers")
    return hashlib.sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest()[:12]


def baseline_answer(use_random, just_measured=None):
    """The baseline's output, saved after the first run because it is slow."""
    key = baseline_cache_key(use_random)
    path = ROOT / ".cache" / f"baseline-{'random' if use_random else 'real'}-{key}.json"
    if just_measured is None:
        if path.is_file():
            return json.loads(path.read_text())
        print("Recording the baseline's answers (first time only)...", file=sys.stderr)
        just_measured = summarise([launch(BASELINE, use_random)])
    path.parent.mkdir(exist_ok=True)
    with NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as f:
        temporary_path = Path(f.name)
        try:
            json.dump(just_measured, f)
            f.close()
            temporary_path.replace(path)
        finally:
            temporary_path.unlink(missing_ok=True)
    return just_measured


def check(name, result, truth, use_random):
    """Return (passed, explanation)."""
    if not result["repeatable"]:
        return False, "gave different answers on different runs"
    if engine_module(name).LOSSY:
        if use_random:
            return None, "lossy, needs real weights to judge"
        rise = result["loss"] / truth["loss"] - 1
        return rise <= MAX_LOSS_RISE, f"lossy, text loss {rise:+.2%}"
    for job, tokens in result["tokens"].items():
        for i, (ours, theirs) in enumerate(zip(tokens, truth["tokens"][job])):
            if ours != theirs:
                return False, f"differs from baseline at {job} token {i}"
    return True, "same as baseline"


def report(run):
    """Draw a saved run. The tests use this too, to check what the lessons quote."""
    new, old = run["results"][run["engine"]], run["results"][run["against"]]
    width = max(18, len(run["engine"]) + 2, len(run["against"]) + 2)
    lines = [f"{run['chip']}, {run['weights']} weights, {new['document_prompt_tokens']}-token document", "",
             f"{'':32}{run['against']:>{width}}{run['engine']:>{width}}"]
    for label, key, unit in (
        ("Clock (both jobs)", "clock", "s"),
        ("Document: time to first token", "document_first_token", "s"),
        ("Document: writing speed", "document_tps", "tok/s"),
        ("Chat: writing speed", "chat_tps", "tok/s"),
        ("Peak memory", "peak_gb", "GB"),
    ):
        lines.append((f"{label:32}" + "".join(f"{r[key]:>{width - 6}.2f} {unit:5}" for r in (old, new))).rstrip())
    lines += ["", f"Output:     {run['output']} ({run['reason']})",
              f"Predicted:  {run['predicted']:.2f}x",
              f"Measured:   {run['measured']:.2f}x" + ("" if run["clear"] else "  (runs overlap: too close to call)")]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("engine")
    parser.add_argument("--against", default=BASELINE, help="engine to beat")
    parser.add_argument("--predict", type=float, help="your guess, e.g. 1.5 for 1.5x faster")
    parser.add_argument("--random", action="store_true", help="use random weights (timing only)")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        return worker(args.engine, args.random)
    if args.engine == args.against:
        parser.error("choose two different engines, for example with --against")
    if args.predict is None:
        parser.error("guess first: --predict 1.5 means you expect it to be 1.5x faster")

    results = {args.engine: [], args.against: []}
    for name in (args.against, args.engine, args.engine, args.against):
        print(f"Running {name}...", file=sys.stderr)
        results[name].append(launch(name, args.random))
    results = {name: summarise(launches) for name, launches in results.items()}
    new, old = results[args.engine], results[args.against]
    truth = baseline_answer(args.random, results.get(BASELINE))
    passed, reason = check(args.engine, new, truth, args.random)
    speedup = old["clock"] / new["clock"]
    # If the slowest run of one overlaps the fastest of the other, do not trust it.
    clear = (new["clock_range"][1] < old["clock_range"][0]
             or old["clock_range"][1] < new["clock_range"][0])

    weights = "random" if args.random else "real"
    mark = {True: "PASS", False: "FAIL", None: "UNKNOWN"}[passed]
    today = datetime.date.today().isoformat()
    record = {"date": today, "chip": chip(), "mlx": mx.__version__, "weights": weights,
              "engine": args.engine, "against": args.against, "predicted": args.predict,
              "measured": speedup, "clear": clear, "output": mark, "reason": reason,
              "results": results}
    print("\n" + report(record))
    with (ROOT / "results" / "runs.jsonl").open("a") as f:
        f.write(json.dumps(record) + "\n")
    print("\nSaved to results/runs.jsonl. Row for LOG.md:\n")
    print(f"| {args.engine} | {args.against} | {chip()} | {weights} | {args.predict:.2f}x | "
          f"{speedup:.2f}x | {new['clock']:.2f} s | {mark} | ? | ? |")


if __name__ == "__main__":
    main()

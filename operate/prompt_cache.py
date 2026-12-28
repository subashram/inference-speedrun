"""Measure MLX-LM's server-side prompt cache with paired streaming requests."""

import argparse
import json
import platform
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from importlib.metadata import version
from pathlib import Path
from statistics import median
from tempfile import TemporaryFile

from common import ROOT, chip
from operate.load import ask, filler, memory_parts


@contextmanager
def server(entries, cache_gib, users):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    command = [
        sys.executable, "-m", "operate.serve", "--host", "127.0.0.1",
        "--port", str(port), "--prompt-cache-size", str(entries),
        "--prompt-cache-bytes", str(cache_gib * 2**30),
        "--prompt-concurrency", "8", "--decode-concurrency", "32",
        "--prefill-step-size", "2048", "--spare", "4",
        # Widen the listener backlog for synchronized bursts. All clients fit.
        "--most-requests", str(max(32, users)),
    ]
    with TemporaryFile() as log, subprocess.Popen(
        command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
    ) as process:
        try:
            deadline = time.monotonic() + 30
            while process.poll() is None and time.monotonic() < deadline:
                try:
                    with urllib.request.urlopen(f"{url}/v1/models", timeout=1) as response:
                        if response.status == 200:
                            break
                except (OSError, urllib.error.URLError):
                    time.sleep(0.1)
            else:
                log.seek(0)
                raise RuntimeError(f"MLX-LM did not start:\n{log.read().decode(errors='replace')}")
            try:
                yield url
            except RuntimeError as error:
                log.seek(0)
                raise RuntimeError(f"{error}\nMLX-LM log:\n{log.read().decode(errors='replace')}") from error
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()


def messages(prefix, revision):
    return [
        {"role": "system", "content": prefix},
        {"role": "user", "content": f"Question {revision}: Explain in detail why the sky is blue."},
    ]


def burst(url, prefixes, revisions, max_tokens):
    gate = threading.Barrier(len(prefixes))

    def request(prefix, revision):
        prompt = messages(prefix, revision)
        gate.wait(timeout=30)
        row = ask(url, None, prompt, max_tokens)
        if "error" in row:
            raise RuntimeError(f"Streaming request failed: {row['error']}")
        if row["answer"] is None or row["prompt"] is None or row["cached"] is None:
            raise RuntimeError("The server did not return answer text and prompt-cache usage")
        return row

    with ThreadPoolExecutor(max_workers=len(prefixes)) as pool:
        futures = [
            pool.submit(request, prefix, revision)
            for prefix, revision in zip(prefixes, revisions, strict=True)
        ]
        rows = [future.result() for future in futures]
    elapsed = max(row["ended"] for row in rows) - min(row["began"] for row in rows)
    return {
        "output_tokens_per_second": sum(row["tokens"] for row in rows) / elapsed,
        "requests": [
            {
                "first_text_s": row["answer"],
                "prompt_tokens": row["prompt"],
                "cached_tokens": row["cached"],
                "completion_tokens": row["tokens"],
            }
            for row in rows
        ],
    }


def measure(words, users, rounds, sharing, entries, cache_gib, *, record_cache=False):
    bursts = []
    with server(entries, cache_gib, users) as url:
        # Load the model and exercise batched prefill before collecting measurements.
        burst(url, [filler(words, f"warmup-{i}") for i in range(users)], range(users), 32)
        warmup_memory = memory_parts(url) if record_cache else None
        for round_index in range(rounds):
            documents = [
                filler(words, f"{words}-{users}-{round_index}-{i}")
                for i in range(users if sharing == "private" else 1)
            ]
            # Change the question on follow-up while keeping the document in place.
            # In shared mode one request primes the prefix before the full burst.
            prime = burst(url, documents, range(users, users + len(documents)), 32)
            if record_cache:
                prime["memory"] = memory_parts(url)
            followup = burst(url, documents if sharing == "private" else documents * users, range(users), 32)
            if record_cache:
                followup["memory"] = memory_parts(url)
            bursts.append({"prime": prime, "followup": followup})
        memory = memory_parts(url)
    return {
        "words": words, "users": users, "sharing": sharing, "entries": entries,
        "bursts": bursts, "memory": memory,
        **({"warmup_memory": warmup_memory} if record_cache else {}),
    }


def positive(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return number


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--words", nargs="+", type=positive, default=[4000, 16000])
    parser.add_argument("--users", nargs="+", type=positive, default=[1, 4, 8])
    parser.add_argument("--rounds", type=positive, default=4)
    parser.add_argument("--sharing", choices=["private", "shared"], default="private")
    parser.add_argument("--cache-entries", type=positive, default=32)
    parser.add_argument("--cache-gib", type=positive, default=8)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    meta = {
        "chip": chip(), "os": platform.platform(), "mlx": version("mlx"), "mlx_lm": version("mlx-lm"),
        "model": "Qwen3-0.6B BF16", "rounds": args.rounds, "cache_gib": args.cache_gib,
        "max_tokens": 32, "prompt_concurrency": 8, "decode_concurrency": 32,
        "prefill_step_size": 2048, "mlx_allocator_cache_bytes": 4_000_000_000,
    }
    with args.output.open("x") as output:
        print(json.dumps({"environment": meta}), file=output, flush=True)
        for index, (words, users) in enumerate(
            (words, users) for words in args.words for users in args.users
        ):
            arms = (0, args.cache_entries) if index % 2 == 0 else (args.cache_entries, 0)
            for entries in arms:
                result = measure(words, users, args.rounds, args.sharing, entries, args.cache_gib)
                print(json.dumps(result), file=output, flush=True)
                rows = [row for pair in result["bursts"] for row in pair["followup"]["requests"]]
                first = median(row["first_text_s"] for row in rows)
                cached = median(row["cached_tokens"] for row in rows)
                print(f"{words:>5} words  {users:>2} users  {entries:>2} entries"
                      f"  first text {first:.3f} s  cached {cached:.0f} tokens", flush=True)


if __name__ == "__main__":
    main()

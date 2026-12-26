"""Pretend to be several people using a model server, and time what each one sees.

    uv run -m operate.load chat --users 1 2 4 8 16 32

Works with any server that has an OpenAI-style /v1/chat/completions.
"""

import argparse
import http.client
import json
import random
import subprocess
import threading
import time
import urllib.request
from datetime import datetime, timezone
from statistics import median
from urllib.parse import urlsplit

from common import ROOT, chip

RESULTS = ROOT / "results" / "load.jsonl"
TOPICS = ["bread", "tides", "bicycles", "volcanoes", "chess", "honey", "bridges", "sleep",
          "glass", "maps", "rust", "kites", "coffee", "comets", "pianos", "soil"]
WORDS = ("the team moved river stone market early report found green small engine south winter "
         "paper before light across number during village second open under machine water").split()


def filler(words, seed):
    """Meaningless text of a known length. The same seed gives the same text."""
    pick = random.Random(seed)
    return " ".join(pick.choice(WORDS) for _ in range(words))


# Each workload returns the messages to send and the most tokens to write back.
# A unique label goes first, because servers reuse the start of prompts they have seen.
def label(n):
    return str(n)[::-1]  # backwards, so that even the first digit keeps changing


def chat(n, who):
    topic = TOPICS[n % len(TOPICS)]
    return [{"role": "user", "content": f"{label(n)} is my request number. Write a long, detailed essay about {topic}."}], 96 + n * 37 % 65


def document(n, who, words=4000):
    text = f"{label(n)} is the document number. {filler(words, n)}\n\nWrite a long, detailed essay about documents like this."
    return [{"role": "user", "content": text}], 96 + n * 37 % 65


def book(n, who):
    return document(n, who, words=16000)


def agent(n, who):  # agents all share the same long instructions, so their starts do match
    task = f"{label(n)} is the task number. Write a long, detailed plan for a project about {TOPICS[n % len(TOPICS)]}."
    return [{"role": "system", "content": filler(2000, "agent")}, {"role": "user", "content": task}], 96 + n * 37 % 65


def followup(n, who):  # each person keeps asking about their own document
    text = f"{label(who)} is the document number. {filler(4000, who)}"
    task = f"Question {n}. Write a long, detailed essay about {TOPICS[n % len(TOPICS)]}."
    return [{"role": "system", "content": text}, {"role": "user", "content": task}], 96 + n * 37 % 65


WORKLOADS = {"chat": chat, "document": document, "book": book, "agent": agent, "followup": followup}


def ask(url, model, messages, max_tokens, stop=None):
    """Send one request. Return what the person waiting would notice."""
    at = urlsplit(url)
    connect = http.client.HTTPSConnection if at.scheme == "https" else http.client.HTTPConnection
    connection = connect(at.hostname, at.port, timeout=300)
    body = {"messages": messages, "max_tokens": max_tokens, "temperature": 0,
            "stream": True, "stream_options": {"include_usage": True}}
    if model:
        body["model"] = model
    first = last = None
    pause, text, answer = 0.0, [], None
    pieces, usage, done = 0, {}, False
    start = time.perf_counter()
    try:
        connection.request("POST", at.path.rstrip("/") + "/v1/chat/completions",
                           json.dumps(body), {"Content-Type": "application/json"})
        response = connection.getresponse()
        if response.status != 200:
            return {"error": f"HTTP {response.status}"}
        for line in response:
            if stop is not None and stop.is_set():
                return {"error": "stopped"}  # hanging up tells the server to give up too
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                done = True
                break
            event = json.loads(data)
            if "error" in event:
                return {"error": str(event["error"])}
            usage = event.get("usage") or usage
            for choice in event.get("choices", []):
                delta = choice.get("delta") or {}
                if delta.get("content") or delta.get("reasoning") or delta.get("reasoning_content"):
                    now = time.perf_counter()
                    pause = max(pause, now - (last or now))
                    first, last = first or now, now
                    if delta.get("content"):  # not thinking out loud, but the answer itself
                        answer = answer or now
                        text.append(delta["content"])
                    pieces += 1
    except (OSError, http.client.HTTPException, ValueError) as error:
        return {"error": f"{type(error).__name__}: {error}"}
    finally:
        connection.close()
    if not done or first is None:
        return {"error": "the answer was cut off" if first else "the answer was empty"}
    tokens = usage.get("completion_tokens") or pieces
    return {
        "first": first - start,
        "speed": (tokens - 1) / (last - first) if tokens > 1 and last > first else None,
        "answer": answer and answer - start,
        "text": "".join(text),
        "pause": pause,
        "tokens": tokens,
        "prompt": usage.get("prompt_tokens"),
        "cached": (usage.get("prompt_tokens_details") or {}).get("cached_tokens"),
        "began": start,
        "ended": last,
    }


def crowd(url, model, workload, users, rounds, seed, guest=None, think=0):
    """Keep `users` requests going at once, and return `rounds` results from each user.

    Everyone's first request is a warm-up. Everyone keeps asking until the slowest
    user is done, so every counted request had the full crowd for company.

    With `think`, everyone pauses about that many seconds before asking again.

    A `guest` workload adds one more person, who gets in the way but isn't counted.
    """
    counted, finished = [[] for _ in range(users)], threading.Event()
    lock = threading.Lock()

    def user(i):
        time.sleep(i * 0.05)  # people don't all press Enter at the same instant
        turn = 0
        while not finished.is_set():
            result = ask(url, model, *workload(seed + turn * users + i, seed + i), finished)
            with lock:
                if turn > 0 and len(counted[i]) < rounds and not finished.is_set():
                    counted[i].append(result)
                if all(len(c) == rounds for c in counted):
                    finished.set()
            if "error" in result:
                time.sleep(0.2)
            finished.wait(think * random.Random(seed + turn * users + i).uniform(0.5, 1.5))
            turn += 1

    def visitor():
        turn = 0
        while not finished.is_set():
            if "error" in ask(url, model, *guest(seed + 5000 + turn, seed + 5000), finished):
                time.sleep(0.2)
            turn += 1

    threads = [threading.Thread(target=user, args=(i,)) for i in range(users)]
    if guest:
        threads.append(threading.Thread(target=visitor))
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return [r for results in counted for r in results]


def summarize(users, results, first, speed):
    good = [r for r in results if "error" not in r]
    row = {"users": users, "requests": len(results), "failed": len(results) - len(good)}
    row["met"] = sum(r["first"] <= first and (r["speed"] is None or r["speed"] >= speed) for r in good)
    row["errors"] = sorted({r["error"] for r in results if "error" in r})
    if good:
        speeds = [r["speed"] for r in good if r["speed"] is not None] or [0.0]
        row |= {
            "first": median(r["first"] for r in good), "first_worst": max(r["first"] for r in good),
            "speed": median(speeds), "speed_worst": min(speeds),
            "pause": median(r["pause"] for r in good), "pause_worst": max(r["pause"] for r in good),
            "thinking": median((r["answer"] or r["ended"] - r["began"]) - r["first"] for r in good),
            "prompt": median(r["prompt"] or 0 for r in good), "cached": median(r["cached"] or 0 for r in good),
            "read": sum((r["prompt"] or 0) - (r["cached"] or 0) for r in good) / len(good),
        }
        # Each user writes this many tokens for every second they spend waiting or reading.
        row["total"] = users * sum(r["tokens"] for r in good) / sum(r["ended"] - r["began"] for r in good)
    return row


def capacity(rows):
    """The most users before anyone missed the target."""
    best = 0
    for row in sorted(rows, key=lambda r: r["users"]):
        if row["met"] < row["requests"]:
            break
        best = row["users"]
    return best


HEADER = ("         first word (s)     tokens/s each     tokens/s   met\n"
          " users   typical  worst    typical  worst    together   target")


def line(row):
    met = f"{row['met']}/{row['requests']}"
    if "first" not in row:
        return f"{row['users']:>6}   every request failed{'':<30}{met}"
    return (f"{row['users']:>6}{row['first']:>10.2f}{row['first_worst']:>7.2f}{row['speed']:>11.0f}"
            f"{row['speed_worst']:>7.0f}{row['total']:>12.0f}   {met}")


def verdict(run):
    n, most = capacity(run["rows"]), max(r["users"] for r in run["rows"])
    target = f"first word within {run['first']:g} s, then {run['speed']:g} tokens/s"
    if n == most:
        return f"Everyone was inside the target ({target}) at every step. Try more than {n}."
    return f"Most users with everyone inside the target ({target}): {n}"


def footer(run):
    lines = [verdict(run)]
    prompts = [r for r in run["rows"] if "prompt" in r]
    if prompts:
        lines.append(f"Typical prompt: {prompts[-1]['prompt']:,.0f} tokens, "
                     f"{prompts[-1]['cached']:,.0f} of them remembered from before")
        if "read" in prompts[-1]:
            lines.append(f"New tokens to read, on average: {prompts[-1]['read']:,.0f}")
    if prompts and "pause" in prompts[-1]:
        lines.append(f"Longest pause in the middle of an answer: typically {prompts[-1]['pause']:.2f} s, "
                     f"worst {prompts[-1]['pause_worst']:.2f} s")
    if prompts and prompts[-1].get("thinking", 0) > 0.05:
        lines.append(f"This model thinks first. People saw thinking, not an answer, for the first "
                     f"{prompts[-1]['thinking']:.1f} s")
    if run.get("memory"):
        full, now = run["memory"]["fullest"], run["memory"]["now"]
        lines.append(f"Memory at its fullest: {full['in_use']:.1f} GB in use, plus {full['spare']:.1f} GB spare")
        lines.append(f"Memory now everyone has left: {now['in_use']:.1f} GB in use. "
                     f"{now['saved']} saved conversations should need {now['saved_gb']:.1f} GB of it")
    if run["memory_gb"]:
        lines.append(f"Most memory the server has used since it started: {run['memory_gb']:.1f} GB")
    return "\n".join(lines)


def memory_parts(url):
    """What our own server says about its memory. Other servers don't have this page."""
    try:
        with urllib.request.urlopen(url.rstrip("/") + "/memory", timeout=5) as response:
            parts = json.load(response)
        return parts if {"now", "fullest"} <= parts.keys() else None
    except (OSError, ValueError, AttributeError):
        return None


def server_memory(url):
    """The most memory our own server has used, in GB, according to macOS.

    Not for other servers. Ollama runs the model in a separate process, and macOS
    doesn't count a model file that is read straight from disk. Use `ollama ps` there.
    """
    at = urlsplit(url)
    if at.hostname not in ("127.0.0.1", "localhost", "::1"):
        return None
    try:
        port = at.port or (443 if at.scheme == "https" else 80)
        pid = subprocess.check_output(["lsof", "-t", "-nP", f"-iTCP:{port}", "-sTCP:LISTEN"], text=True).split()[0]
        out = subprocess.check_output(["footprint", "-p", pid, "-f", "bytes"], text=True, stderr=subprocess.DEVNULL)
        peak = next(l for l in out.splitlines() if "phys_footprint_peak" in l)
        return int(peak.split(":")[1].split()[0]) / 1e9
    except (OSError, subprocess.CalledProcessError, StopIteration, IndexError, ValueError):
        return None


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("workload", choices=WORKLOADS)
    parser.add_argument("--users", type=int, nargs="+", default=[1, 2, 4, 8, 16, 32])
    parser.add_argument("--first", type=float, default=2, help="target: seconds to the first word")
    parser.add_argument("--speed", type=float, default=15, help="target: tokens per second after that")
    parser.add_argument("--rounds", type=int, default=2, help="requests to count from each user")
    parser.add_argument("--guest", choices=WORKLOADS, help="add one more person, sending these")
    parser.add_argument("--think", type=float, default=0, help="seconds people pause before asking again")
    parser.add_argument("--url", default="http://127.0.0.1:8080")
    parser.add_argument("--model", help="model name, if the server needs one")
    parser.add_argument("--note", default="", help="a reminder of what you changed, saved with the results")
    args = parser.parse_args()
    if min(args.users) < 1 or args.rounds < 1:
        parser.error("--users and --rounds must be at least 1")

    probe = ask(args.url, args.model, [{"role": "user", "content": "Say hello."}], 4)
    if "error" in probe:
        raise SystemExit(f"No answer from {args.url} ({probe['error']}).\n"
                         "Start a server in another terminal: uv run -m operate.serve")

    run = {"when": datetime.now(timezone.utc).isoformat(timespec="seconds"), "chip": chip(), "url": args.url,
           "model": args.model, "note": args.note, "workload": args.workload, "guest": args.guest, "think": args.think, "first": args.first,
           "speed": args.speed, "rounds": args.rounds, "rows": []}
    print(HEADER)
    seed = int(time.time()) * 1000  # new prompts every run, so none are remembered from the last one
    for users in sorted(set(args.users)):
        results = crowd(args.url, args.model, WORKLOADS[args.workload], users, args.rounds, seed,
                        WORKLOADS.get(args.guest), args.think)
        seed += 10_000
        run["rows"].append(summarize(users, results, args.first, args.speed))
        print(line(run["rows"][-1]), flush=True)
        for error in run["rows"][-1]["errors"]:
            print(f"       failed: {error}")
    time.sleep(1)  # let the server notice that everyone has left
    run["memory"] = memory_parts(args.url)
    run["memory_gb"] = server_memory(args.url) if run["memory"] else None
    print("\n" + footer(run))
    RESULTS.parent.mkdir(exist_ok=True)
    with RESULTS.open("a") as f:
        f.write(json.dumps(run) + "\n")


if __name__ == "__main__":
    main()

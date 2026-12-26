"""Break the server on purpose, while nobody depends on it.

    uv run -m operate.drill overload    100 people ask at the same moment
    uv run -m operate.drill hangup      30 people leave halfway through long answers
    uv run -m operate.drill restart     the server is killed, then started again
    uv run -m operate.drill soak        steady use for an hour, watching for slow leaks

The first, second and last need a server running. `restart` starts its own, on port 8090.
"""

import argparse
import signal
import subprocess
import sys
import threading
import time
from statistics import median

from common import save
from operate.load import ask, chat, document, followup, memory_parts

lines = []


def say(text=""):
    lines.append(text)
    print(text, flush=True)


def together(jobs):
    """Run several requests at the same moment."""
    results = [None] * len(jobs)

    def go(i, job):
        results[i] = job()

    threads = [threading.Thread(target=go, args=item) for item in enumerate(jobs)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return results


def overload(args, seed):
    n = 100
    results = together([lambda i=i: ask(args.url, args.model, *chat(seed + i, 0)) for i in range(n)])
    good = sorted(r["first"] for r in results if "error" not in r)
    busy = sum(r.get("error") == "HTTP 503" for r in results)
    say(f"{n} people asked at once")
    say(f"  answered:         {len(good)}")
    say(f"  told it was busy: {busy}")
    say(f"  failed:           {n - len(good) - busy}")
    for error in sorted({r["error"] for r in results if "error" in r} - {"HTTP 503"}):
        say(f"    {error}")
    if good:
        say(f"  first word:       typically {median(good):.1f} s, worst {good[-1]:.1f} s")


def hangup(args, seed):
    def probe(n):
        r = ask(args.url, args.model, *chat(seed + n, 0))
        return f"first word {r['first']:.2f} s, then {r['speed']:.0f} tokens/s" if "error" not in r else r["error"]

    probe(0)
    say(f"Alone:                       {probe(1)}")
    leave = threading.Event()
    long = [threading.Thread(target=ask, args=(args.url, args.model, chat(seed + 10 + i, 0)[0], 3000, leave))
            for i in range(30)]
    for t in long:
        t.start()
    time.sleep(2)
    say(f"With 30 others writing:      {probe(2)}")
    leave.set()
    for t in long:
        t.join()
    time.sleep(1)
    say(f"After those 30 hung up:      {probe(3)}")


def restart(args, seed):
    url = "http://127.0.0.1:8090"

    def begin():
        server = subprocess.Popen([sys.executable, "-m", "operate.serve", "--port", "8090", *args.server.split()],
                                  stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        start = time.perf_counter()
        while "error" in ask(url, None, [{"role": "user", "content": "Hi"}], 2):
            if server.poll() is not None or time.perf_counter() - start > 120:
                raise SystemExit("The server didn't start. Is something else using port 8090?")
            time.sleep(0.1)
        return server, time.perf_counter() - start

    server, _ = begin()
    try:
        ask(url, None, *followup(seed, seed))
        before = ask(url, None, *followup(seed + 1, seed))
        killer = threading.Timer(1, server.send_signal, [signal.SIGKILL])
        killer.start()
        results = together([lambda i=i: ask(url, None, chat(seed + 10 + i, 0)[0], 3000) for i in range(4)])
        server.wait()
        say(f"Killed with 4 answers in progress: {sum('error' in r for r in results)} of them were cut off")
        server, took = begin()
        say(f"Back and answering after {took:.1f} s")
        after = ask(url, None, *followup(seed + 2, seed))
        say(f"A returning user's first word: {before['first']:.2f} s before, {after['first']:.2f} s after")
        say(f"Tokens it remembered for them: {before['cached']:,} before, {after['cached']:,} after")
    finally:
        server.kill()
        server.wait()


def soak(args, seed):
    say("minute   answered  failed   first word (s)   tokens/s    memory (GB)")
    say("                            typical  worst      each   in use  spare")
    end, minute, turn = time.time() + args.minutes * 60, 0, 0
    while time.time() < end:
        minute += 1
        stop, results, lock = time.time() + 60, [], threading.Lock()

        def user(i):
            n = 0
            while time.time() < stop:
                workload = document if i == 0 else chat
                r = ask(args.url, args.model, *workload(seed + turn + n * 6 + i, seed + i))
                with lock:
                    results.append(r)
                n += 1
                time.sleep(0.5)

        together([lambda i=i: user(i) for i in range(6)])
        turn += 10_000
        good = [r for r in results if "error" not in r]
        parts = (memory_parts(args.url) or {}).get("now")
        memory = f"{parts['in_use']:>7.1f}{parts['spare']:>7.1f}" if parts else "    not shown"
        if good:
            say(f"{minute:>6}{len(good):>11}{len(results) - len(good):>8}{median(r['first'] for r in good):>11.2f}"
                f"{max(r['first'] for r in good):>7.2f}{median(r['speed'] or 0 for r in good):>10.0f}  {memory}")
        else:
            say(f"{minute:>6}{0:>11}{len(results):>8}   nobody got an answer")


DRILLS = {"overload": overload, "hangup": hangup, "restart": restart, "soak": soak}

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("drill", choices=DRILLS)
    parser.add_argument("--url", default="http://127.0.0.1:8080")
    parser.add_argument("--model")
    parser.add_argument("--minutes", type=int, default=60, help="for soak")
    parser.add_argument("--server", default="", help="for restart: options for operate.serve, in quotes")
    parser.add_argument("--note", default="")
    args = parser.parse_args()
    if args.drill != "restart" and "error" in ask(args.url, args.model, [{"role": "user", "content": "Hi"}], 2):
        raise SystemExit(f"No answer from {args.url}. Start a server first: uv run -m operate.serve")
    DRILLS[args.drill](args, int(time.time()) * 1000)
    save(args.drill, args, "\n".join(lines))

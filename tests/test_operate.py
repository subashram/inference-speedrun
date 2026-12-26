"""Check the load tester against a fake server whose speed we choose."""

import argparse
import json
import re
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from common import ROOT
from operate import budget, drill, load, quality, serve

FIRST, GAP, TOKENS = 0.2, 0.02, 20


class Fake(BaseHTTPRequestHandler):
    now, most, lock = 0, 0, threading.Lock()

    def do_POST(self):
        self.rfile.read(int(self.headers["Content-Length"]))
        kind = self.path.split("/")[1]
        if kind == "broken":
            self.send_error(500)
            return
        if kind == "busy":
            self.send_error(503)
            return
        with Fake.lock:
            Fake.now += 1
            Fake.most = max(Fake.most, Fake.now)
        try:
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b": still reading\n\n")
            self.event({"choices": [{"delta": {"role": "assistant", "content": ""}}]})  # not a word yet
            time.sleep(FIRST)
            sent = []
            for i in range(TOKENS):
                sent.append(time.perf_counter())
                self.event({"choices": [{"delta": {"content": "hi "}}]})
                if kind == "cut" and i == 3:
                    return
                if i < TOKENS - 1:
                    time.sleep(GAP)
            Fake.speed = (TOKENS - 1) / (sent[-1] - sent[0])  # sleeps run late on a busy Mac
            self.event({"choices": [], "usage": {"completion_tokens": TOKENS, "prompt_tokens": 7}})
            self.wfile.write(b"data: [DONE]\n\n")
        except ConnectionError:
            pass
        finally:
            with Fake.lock:
                Fake.now -= 1

    def event(self, data):
        self.wfile.write(f"data: {json.dumps(data)}\n\n".encode())

    def log_message(self, *args):
        pass


@pytest.fixture(scope="module")
def url():
    ThreadingHTTPServer.request_queue_size = 128
    server = ThreadingHTTPServer(("127.0.0.1", 0), Fake)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()


def test_times_match_the_server(url):
    result = load.ask(url, None, [], 20)
    assert FIRST <= result["first"] < FIRST + 0.1
    assert result["speed"] == pytest.approx(Fake.speed, rel=0.05)
    assert (result["tokens"], result["prompt"]) == (TOKENS, 7)


@pytest.mark.parametrize("kind, reason", [("broken", "HTTP 500"), ("cut", "cut off")])
def test_bad_answers_are_failures(url, kind, reason):
    assert reason in load.ask(f"{url}/{kind}", None, [], 20)["error"]


def test_no_server_is_a_failure():
    assert "Refused" in load.ask("http://127.0.0.1:9", None, [], 20)["error"]


def test_the_crowd_stays_full(url):
    Fake.most = 0
    results = load.crowd(url, None, load.chat, users=5, rounds=2, seed=0)
    assert len(results) == 10 and not any("error" in r for r in results)
    assert Fake.most == 5


def test_a_failing_server_scores_zero(url):
    row = load.summarize(2, load.crowd(f"{url}/broken", None, load.chat, 2, 1, 0), 2, 15)
    assert (row["failed"], row["met"], load.capacity([row])) == (2, 0, 0)
    assert "every request failed" in load.line(row)


def test_summary():
    def answer(first, speed):
        return {"first": first, "speed": speed, "pause": 0.1, "answer": first, "tokens": 100, "prompt": 5, "cached": None, "text": "", "began": 0, "ended": 4}

    row = load.summarize(2, [answer(1, 20), answer(3, 40), {"error": "x"}], 2, 15)
    assert (row["met"], row["requests"], row["failed"]) == (1, 3, 1)
    assert (row["first"], row["first_worst"], row["speed"], row["speed_worst"]) == (2, 3, 30, 20)
    assert row["total"] == 50  # two users, each getting 100 tokens every 4 seconds


def test_capacity_stops_at_the_first_miss():
    rows = [{"users": u, "met": m, "requests": 4} for u, m in [(1, 4), (2, 4), (4, 3), (8, 4)]]
    assert load.capacity(rows) == 2


@pytest.mark.parametrize("name", ["chat", "document", "book"])
def test_prompts_do_not_share_a_start(name):
    starts = {load.WORKLOADS[name](n, 0)[0][0]["content"][:1] for n in range(1000, 1010)}
    assert len(starts) == 10


def test_agents_share_their_instructions():
    (a, _), (b, _) = load.agent(1, 1), load.agent(2, 2)
    assert a[0] == b[0] and a[1] != b[1]


def test_followups_keep_their_own_document():
    (a, _), (b, _), (c, _) = load.followup(1, 7), load.followup(2, 7), load.followup(3, 8)
    assert a[0] == b[0] != c[0] and a[1] != b[1]


def test_a_guest_joins_but_is_not_counted(url):
    Fake.most = 0
    assert len(load.crowd(url, None, load.chat, 2, 1, 0, guest=load.chat)) == 2
    assert Fake.most == 3


def test_people_pause_to_think(url):
    start = time.time()
    load.crowd(url, None, load.chat, 1, 2, 0, think=1)
    assert time.time() - start > 1


def test_the_answer_is_kept(url):
    assert load.ask(url, None, [], 20)["text"] == "hi " * TOKENS


def test_the_drills_run(url, capsys):
    args = argparse.Namespace(url=url, model=None)
    drill.overload(args, 0)
    assert "100 people asked at once" in capsys.readouterr().out
    drill.hangup(args, 0)
    assert "After those 30 hung up:      first word" in capsys.readouterr().out


def test_busy_is_not_a_failure(url, capsys):
    drill.overload(argparse.Namespace(url=f"{url}/busy", model=None), 0)
    out = capsys.readouterr().out
    assert "told it was busy: 100" in out and "failed:           0" in out


@pytest.mark.parametrize("answer, ok", [("Casa Verde.", True), ("The Alma", False), ("Alma, now Casa Verde", False)])
def test_marking(answer, ok):
    pattern = next(p for _, q, p in quality.QUESTIONS if "Which hotel" in q)
    assert quality.right(answer, pattern) is ok


def test_capitals_matter_when_asked_for():
    pattern = next(p for _, q, p in quality.QUESTIONS if "banana" in q)
    assert quality.right("BANANA", pattern) and not quality.right("banana", pattern)


def test_memory_budget():
    assert budget.per_token(budget.QWEN3_0_6B) == 28 * 2 * 8 * 128 * 2


def test_one_at_a_time():
    _, args = serve.split_options(["--one-at-a-time", "--spare", "2", "--port", "8081"])
    assert "--spare" not in args
    assert args[args.index("--decode-concurrency") + 1] == "1"
    assert "--one-at-a-time" not in args and args[args.index("--port") + 1] == "8081"


@pytest.mark.parametrize("page", sorted((ROOT / "operate").glob("[0-9]*.md")), ids=lambda p: p.stem)
def test_pages_quote_saved_runs(page):
    runs = [json.loads(line) for line in load.RESULTS.read_text().splitlines()]
    shown = ["\n".join([load.HEADER, *map(load.line, r["rows"]), "", load.footer(r)]) + "\n" for r in runs]
    checks = (ROOT / "results" / "checks.jsonl").read_text().splitlines()
    shown += [json.loads(line)["output"] for line in checks]
    for options in re.findall(r"^uv run -m operate.budget (.*)$", page.read_text(), re.M):
        shown.append(subprocess.check_output([sys.executable, "-m", "operate.budget", *options.split()],
                                             text=True, cwd=ROOT))
    blocks = re.findall(r"^```text\n(.*?)^```", page.read_text(), re.S | re.M)
    assert blocks
    for block in blocks:
        assert any(block in run for run in shown), block

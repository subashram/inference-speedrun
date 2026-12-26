"""Serve Qwen3-0.6B with mlx-lm, on this Mac only. Stop it with Ctrl-C.

    uv run -m operate.serve                    batches users together
    uv run -m operate.serve --one-at-a-time    makes them queue

Extra options for the lessons:

    --copy-saved        lesson 3: really copy saved conversations (fixes a memory leak)
    --spare GB          lesson 3: the most unused memory MLX may keep for later
    --most-requests N   lesson 7: turn people away when N requests are already in progress

Any other option goes straight to mlx-lm's server, such as --port 8081.
"""

import argparse
import json
import socketserver
import sys
import threading
import time

from common import MODEL_DIR

# Qwen3's chat format with thinking turned off, the same as chat() in common.py.
TEMPLATE = (
    "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}"
    "{% if add_generation_prompt %}<|im_start|>assistant\n<think>\n\n</think>\n\n{% endif %}"
)


def split_options(args):
    """Return our own options, and the command line for mlx-lm's server."""
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--one-at-a-time", action="store_true")
    parser.add_argument("--copy-saved", action="store_true")
    parser.add_argument("--spare", type=float)
    parser.add_argument("--most-requests", type=int)
    ours, rest = parser.parse_known_args(args)
    if ours.one_at_a_time:
        rest += ["--decode-concurrency", "1", "--prompt-concurrency", "1"]
    return ours, ["mlx_lm.server", "--model", str(MODEL_DIR), "--chat-template", TEMPLATE,
                  "--log-level", "WARNING", *rest]


def copy_saved_conversations():
    """mlx-lm 0.32.2 asks for a copy of each conversation it saves, but MLX is lazy and
    doesn't make the copy until someone needs it. Until then the whole batch stays in memory."""
    import mlx.core as mx
    from mlx_lm.models.cache import BatchKVCache

    extract = BatchKVCache.extract

    def extract_now(self, index):
        saved = extract(self, index)
        mx.eval(saved.keys, saved.values)
        return saved

    BatchKVCache.extract = extract_now


def report_memory(server):
    """Add a /memory page: what the server holds now, and what it held at its fullest."""
    import mlx.core as mx

    saved, fullest = [], {}
    start = server.LRUPromptCache.__init__

    def remember(self, *args, **kwargs):
        start(self, *args, **kwargs)
        saved.append(self)

    server.LRUPromptCache.__init__ = remember

    def now():
        return {"in_use": mx.get_active_memory() / 1e9, "spare": mx.get_cache_memory() / 1e9,
                "saved": len(saved[0]) if saved else 0, "saved_gb": saved[0].nbytes / 1e9 if saved else 0}

    def watch():
        while True:
            seen = now()
            if seen["in_use"] + seen["spare"] > fullest.get("in_use", 0) + fullest.get("spare", 0):
                fullest.update(seen)
            time.sleep(0.05)

    threading.Thread(target=watch, daemon=True).start()
    get = server.APIHandler.do_GET

    def do_GET(self):
        if self.path != "/memory":
            return get(self)
        self._set_completion_headers(200)
        self.end_headers()
        self.wfile.write(json.dumps({"now": now(), "fullest": fullest}).encode())

    server.APIHandler.do_GET = do_GET


def turn_people_away(server, most):
    """Say "busy" straight away, instead of letting an endless queue build up."""
    # Python's web server lets only 5 new connections wait at the door, and hangs up on the
    # rest. Widen the door, so that everyone at least hears that we're busy.
    socketserver.TCPServer.request_queue_size = 128
    places = threading.BoundedSemaphore(most)
    post = server.APIHandler.do_POST

    def do_POST(self):
        if not places.acquire(blocking=False):
            self.rfile.read(int(self.headers.get("Content-Length", 0)))
            self.send_response(503)
            self.send_header("Retry-After", "5")
            self.end_headers()
            self.wfile.write(b'{"error": "Busy. Try again in a few seconds."}')
            return
        try:
            post(self)
        finally:
            places.release()

    server.APIHandler.do_POST = do_POST


def quiet_hangups(server, request, client_address):
    """People close the tab halfway through an answer. That isn't worth an error report."""
    if not isinstance(sys.exception(), ConnectionError):
        report_error(server, request, client_address)


report_error = socketserver.BaseServer.handle_error


def main():
    if {"-h", "--help"} & set(sys.argv):
        raise SystemExit(__doc__)
    if not (MODEL_DIR / "model.safetensors").is_file():
        raise SystemExit(f"No weights in {MODEL_DIR}. See README.md.")
    ours, sys.argv = split_options(sys.argv[1:])

    import mlx.core as mx
    from mlx_lm import server

    if ours.copy_saved:
        copy_saved_conversations()
    if ours.spare is not None:
        mx.set_cache_limit(int(ours.spare * 1e9))
    if ours.most_requests:
        turn_people_away(server, ours.most_requests)
    report_memory(server)
    socketserver.BaseServer.handle_error = quiet_hangups
    print("Starting on http://127.0.0.1:8080 unless you chose another port. Ctrl-C stops it.", flush=True)
    server.main()


if __name__ == "__main__":
    main()

"""Talk to an engine:  uv run run.py 000_baseline "Why is the sky blue?" """

import argparse

from common import chat, engine_module, load_model, tokenizer

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("engine")
parser.add_argument("prompt")
parser.add_argument("-n", type=int, default=100, help="maximum tokens to write")
args = parser.parse_args()

engine = engine_module(args.engine).Engine(*load_model())
tok = tokenizer()
end = tok.token_to_id("<|im_end|>")
out, shown = [], ""
for token in engine.generate(tok.encode(chat(args.prompt)).ids, args.n):
    if token == end:
        break
    out.append(token)
    text = tok.decode(out)
    if not text.endswith("\ufffd"):  # wait for the rest of a split character
        print(text[len(shown):], end="", flush=True)
        shown = text
print()

"""Work out how much memory a server should need, before you run it.

    uv run -m operate.budget --users 16 --tokens 4200 --saved 10
"""

import argparse
import json
import math
import struct

from common import MODEL_DIR, QWEN3_0_6B

BYTES = 2  # Qwen3's weights and conversations are stored as 16-bit numbers


def per_token(c):
    """Every layer keeps one key and one value for every token."""
    return c["num_hidden_layers"] * 2 * c["num_key_value_heads"] * c["head_dim"] * BYTES


def model_size(folder=MODEL_DIR):
    with (folder / "model.safetensors").open("rb") as f:
        header = json.loads(f.read(struct.unpack("<Q", f.read(8))[0]))
    # The file has the embedding table twice, but only one copy is loaded.
    return sum(math.prod(t["shape"]) for name, t in header.items()
               if name not in ("__metadata__", "lm_head.weight")) * BYTES


def report(users, tokens, saved):
    each = per_token(QWEN3_0_6B) * tokens
    rows = [("The model", model_size()), (f"{users} people's conversations", users * each),
            (f"{saved} saved conversations", saved * each)]
    lines = [f"One token of conversation: {per_token(QWEN3_0_6B) / 1024:.0f} KB",
             f"One conversation of {tokens:,} tokens: {each / 1e9:.2f} GB", ""]
    lines += [f"{name:<28}{size / 1e9:>6.1f} GB" for name, size in rows]
    lines.append(f"{'Total':<28}{sum(size for _, size in rows) / 1e9:>6.1f} GB")
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--users", type=int, default=1)
    parser.add_argument("--tokens", type=int, default=4200, help="prompt and answer together")
    parser.add_argument("--saved", type=int, default=10, help="finished conversations kept for reuse")
    args = parser.parse_args()
    print(report(args.users, args.tokens, args.saved))

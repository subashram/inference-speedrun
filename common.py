"""Shared plumbing: find engines, load weights, turn text into tokens."""

import importlib.util
import json
import os
import platform
import subprocess
from datetime import datetime, timezone
from pathlib import Path

# On M5 chips MLX speeds up 32-bit matrix multiplies by quietly using fewer bits,
# but not when multiplying a single row. That makes a correct KV cache look wrong.
# Turn it off, so 32-bit means 32-bit. Must be set before MLX does any work.
os.environ.setdefault("MLX_ENABLE_TF32", "0")

import mlx.core as mx  # noqa: E402

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "models" / "Qwen3-0.6B"
BASELINE = "000_baseline"

# The real Qwen3-0.6B shape, so random weights cost the same to run as real ones.
QWEN3_0_6B = {
    "model_type": "qwen3",
    "hidden_size": 1024,
    "intermediate_size": 3072,
    "num_hidden_layers": 28,
    "num_attention_heads": 16,
    "num_key_value_heads": 8,
    "head_dim": 128,
    "rms_norm_eps": 1e-6,
    "rope_theta": 1000000,
    "max_position_embeddings": 40960,
    "tie_word_embeddings": True,
    "vocab_size": 151936,
}


def engine_module(name):
    path = ROOT / "engines" / f"{name}.py"
    if name.startswith("solutions/"):
        path = ROOT / f"{name}.py"
    if not path.is_file():
        found = ", ".join(sorted(p.stem for p in path.parent.glob("*.py")))
        raise SystemExit(f"No engine called {name!r}. Found: {found}")
    spec = importlib.util.spec_from_file_location(f"engine_{name}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def random_weights(c, seed=0):
    """Correctly shaped noise. Fine for timing, useless for writing."""
    mx.random.seed(seed)
    d, h, hd = c["hidden_size"], c["intermediate_size"], c["head_dim"]
    q, kv = c["num_attention_heads"] * hd, c["num_key_value_heads"] * hd
    shapes = {"model.embed_tokens.weight": (c["vocab_size"], d), "model.norm.weight": (d,)}
    if not c["tie_word_embeddings"]:
        shapes["lm_head.weight"] = (c["vocab_size"], d)
    for i in range(c["num_hidden_layers"]):
        p = f"model.layers.{i}"
        shapes |= {
            f"{p}.input_layernorm.weight": (d,),
            f"{p}.post_attention_layernorm.weight": (d,),
            f"{p}.self_attn.q_proj.weight": (q, d),
            f"{p}.self_attn.k_proj.weight": (kv, d),
            f"{p}.self_attn.v_proj.weight": (kv, d),
            f"{p}.self_attn.o_proj.weight": (d, q),
            f"{p}.self_attn.q_norm.weight": (hd,),
            f"{p}.self_attn.k_norm.weight": (hd,),
            f"{p}.mlp.gate_proj.weight": (h, d),
            f"{p}.mlp.up_proj.weight": (h, d),
            f"{p}.mlp.down_proj.weight": (d, h),
        }
    return {
        name: mx.ones(s) if len(s) == 1 else mx.random.normal(s) * s[-1] ** -0.5
        for name, s in shapes.items()
    }


def load_model(random=False):
    if random:
        return QWEN3_0_6B, random_weights(QWEN3_0_6B)
    if not (MODEL_DIR / "model.safetensors").is_file():
        raise SystemExit(f"No weights in {MODEL_DIR}. See README.md, or pass --random.")
    config = json.loads((MODEL_DIR / "config.json").read_text())
    weights = mx.load(str(MODEL_DIR / "model.safetensors"))
    if config["tie_word_embeddings"]:
        weights.pop("lm_head.weight", None)  # the file has a second copy of the embedding table
    return config, weights


def tokenizer():
    from tokenizers import Tokenizer

    return Tokenizer.from_file(str(MODEL_DIR / "tokenizer.json"))


def chat(text):
    """Qwen3's chat format, with thinking turned off."""
    return (
        f"<|im_start|>user\n{text}<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )


def save(tool, args, output):
    """Keep what a tool printed. The lessons quote these, and the tests check the quotes."""
    with (ROOT / "results" / "checks.jsonl").open("a") as f:
        f.write(json.dumps({"when": datetime.now(timezone.utc).isoformat(timespec="seconds"), "tool": tool,
                            "options": vars(args) if args else {}, "output": output + "\n"}) + "\n")


def chip():
    if platform.system() != "Darwin":
        return platform.machine()
    return subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()

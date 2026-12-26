"""Check every engine in engines/ on a tiny random model. Runs in seconds.

New attempts are picked up automatically. mlx-lm is the independent answer key.
"""

import mlx.core as mx
import pytest

from common import BASELINE, QWEN3_0_6B, ROOT, engine_module, random_weights

TINY = QWEN3_0_6B | {
    "hidden_size": 64,
    "intermediate_size": 128,
    "num_hidden_layers": 3,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 16,
    "vocab_size": 256,
}
IDS = [3, 141, 59, 26, 53, 58, 97, 93, 238, 46, 26, 43]
ENGINES = sorted(p.stem for p in (ROOT / "engines").glob("*.py"))
ENGINES += sorted(f"solutions/{p.stem}" for p in (ROOT / "solutions").glob("*.py"))


def build(name, tied=True):
    config = TINY | {"tie_word_embeddings": tied}
    module = engine_module(name)
    return module, module.Engine(config, random_weights(config))


@pytest.mark.parametrize("tied", [True, False])
def test_baseline_matches_mlx_lm(tied):
    ours = build(BASELINE, tied)[1].logits(IDS)
    theirs = build("mlx_lm_reference", tied)[1].logits(IDS)
    assert ours.shape == (len(IDS), TINY["vocab_size"])
    assert mx.abs(ours - theirs).max().item() < 1e-4


@pytest.mark.parametrize("name", ENGINES)
def test_engine_matches_baseline(name):
    module, engine = build(name)
    _, baseline = build(BASELINE)
    tokens = list(engine.generate(IDS, 24))
    logits = engine.logits(IDS)
    assert len(tokens) == 24
    assert logits.shape == (len(IDS), TINY["vocab_size"])
    if module.LOSSY:
        return  # bench.py judges lossy engines by quality instead
    assert mx.abs(logits - baseline.logits(IDS)).max().item() < 1e-3
    assert tokens == list(baseline.generate(IDS, 24))


@pytest.mark.parametrize("name", ENGINES)
def test_second_prompt_starts_fresh(name):
    """A cache left over from one prompt must not leak into the next."""
    _, engine = build(name)
    first = list(engine.generate(IDS, 8))
    list(engine.generate(IDS[::-1], 8))
    assert list(engine.generate(IDS, 8)) == first

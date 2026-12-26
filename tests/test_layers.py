"""Check every layers/step*.py against NumPy, on small matrices."""

import pytest

from layers import shared
from layers.compare import TOLERANCE, error, versions

SMALL = {"layers": 2, "dim": 64, "hidden": 192}


@pytest.mark.parametrize("tokens", [1, 7, 70])
@pytest.mark.parametrize("name", versions(solutions=True))
def test_matches_numpy(name, tokens):
    module, variant = versions(solutions=True)[name]
    weights, x = shared.make_weights(**SMALL), shared.make_input(tokens, SMALL["dim"])
    truth = versions()["numpy"][0].Mlp(weights, x).run()
    engine = module.Mlp(weights, x, variant)
    assert error(engine.run(), truth) <= TOLERANCE
    assert error(engine.run(), truth) <= TOLERANCE  # and again, in case state leaks
    assert error(x, truth) > 5 * TOLERANCE  # doing nothing must not pass

"""Step 5: Core ML. Hand over the whole model and let Apple run it.

There is no loop at run time and no control over threads. We describe the model
once, Core ML compiles it for a fixed input size, and we say which hardware it may
use. That is a request, not an order: ask devices() where it really plans to run.
"""

import tempfile
from collections import Counter

import coremltools as ct
import numpy as np
from coremltools.converters.mil import Builder as mb
from coremltools.converters.mil import mil
from coremltools.models.compute_plan import MLComputePlan

VARIANTS = {
    "cpu": ct.ComputeUnit.CPU_ONLY,
    "gpu": ct.ComputeUnit.CPU_AND_GPU,
    "neural": ct.ComputeUnit.CPU_AND_NE,
}


def convert(weights, tokens):
    dim = weights[0]["gate"].shape[1]

    # The Neural Engine is built for images, so we dress our data up as one:
    # (batch, channels, height, width) = (1, dim, 1, tokens). A matrix multiply
    # then becomes a convolution that looks at one pixel (one token) at a time.
    @mb.program(
        input_specs=[mb.TensorSpec((1, dim, 1, tokens), dtype=mil.types.fp16)],
        opset_version=ct.target.iOS18,
    )
    def program(x):
        def linear(x, weight):
            return mb.conv(x=x, weight=weight.astype(np.float16)[:, :, None, None])

        for w in weights:
            gate = mb.silu(x=linear(x, w["gate"]))
            hidden = mb.mul(x=gate, y=linear(x, w["up"]))
            x = mb.add(x=x, y=linear(hidden, w["down"]))
        return mb.identity(x=x, name="out")

    return program


class Mlp:
    def __init__(self, weights, x, variant="neural"):
        self.folder = tempfile.TemporaryDirectory()  # deleted along with this object
        self.units = VARIANTS[variant]
        self.model = ct.convert(
            convert(weights, len(x)),
            convert_to="mlprogram",
            minimum_deployment_target=ct.target.iOS18,
            compute_units=self.units,
            package_dir=f"{self.folder.name}/mlp.mlpackage",
        )
        self.x = {"x": x.T[None, :, None, :].astype(np.float16)}

    def run(self):
        return self.model.predict(self.x)["out"][0, :, 0, :].T

    def devices(self):
        """Count the steps Core ML plans to run on each kind of hardware."""
        plan = MLComputePlan.load_from_path(self.model.get_compiled_model_path(), self.units)
        steps = plan.model_structure.program.functions["main"].block.operations
        usage = [plan.get_compute_device_usage_for_mlprogram_operation(s) for s in steps]
        names = [type(u.preferred_compute_device).__name__ for u in usage if u]
        short = {"MLCPUComputeDevice": "CPU", "MLGPUComputeDevice": "GPU",
                 "MLNeuralEngineComputeDevice": "Neural Engine"}
        return dict(Counter(short.get(n, n) for n in names))

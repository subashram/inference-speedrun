"""Step 4b: for one token, have 32 threads share each output number.

Good for a few tokens and poor for many, so many tokens still go to step 4a.
"""

import mlx.core as mx

from layers import step2_mlx
from solutions.kernels import step4a_four_at_once

SOURCE = """
    // One SIMD group (32 threads) makes 8 output numbers. Each thread adds up
    // its own share of the width, then simd_sum adds the 32 shares together.
    uint lane = thread_index_in_simdgroup;
    uint token = threadgroup_position_in_grid.y;
    uint column = threadgroup_position_in_grid.x * 8;
    uint width = weight_shape[1];

    const device vec<T, 4>* a = (const device vec<T, 4>*)(x + token * width);
    const device vec<T, 4>* b = (const device vec<T, 4>*)(weight + column * width);

    float total[8] = {0};
    for (uint i = lane; i < width / 4; i += 32) {
        float4 value = float4(a[i]);
        for (uint row = 0; row < 8; row++) {
            total[row] += dot(value, float4(b[row * (width / 4) + i]));
        }
    }
    for (uint row = 0; row < 8; row++) {
        float sum = simd_sum(total[row]);
        if (lane == 0) out[token * weight_shape[0] + column + row] = T(sum);
    }
"""

kernel = mx.fast.metal_kernel(
    name="one_token", input_names=["x", "weight"], output_names=["out"], source=SOURCE
)


def linear(x, weight):
    tokens, columns = x.shape[0], weight.shape[0]
    return kernel(
        inputs=[x, weight],
        template=[("T", x.dtype)],
        grid=(columns // 8 * 32, tokens, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(tokens, columns)],
        output_dtypes=[x.dtype],
    )[0]


class Mlp(step4a_four_at_once.Mlp):
    def linear(self, x, weight):
        return linear(x, weight) if x.shape[0] < 8 else super().linear(x, weight)

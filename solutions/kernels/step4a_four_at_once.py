"""Step 4a: read four numbers at a time, and pick a better shape for thread groups."""

import mlx.core as mx

from layers import step2_mlx

SOURCE = """
    uint column = thread_position_in_grid.x;
    uint token = thread_position_in_grid.y;
    uint width = weight_shape[1];

    // The same memory, seen as groups of four numbers.
    const device half4* a = (const device half4*)(x + token * width);
    const device half4* b = (const device half4*)(weight + column * width);

    float4 total = 0;
    for (uint i = 0; i < width / 4; i++) {
        total += float4(a[i]) * float4(b[i]);
    }
    out[token * weight_shape[0] + column] = half(total.x + total.y + total.z + total.w);
"""

kernel = mx.fast.metal_kernel(
    name="four_at_once", input_names=["x", "weight"], output_names=["out"], source=SOURCE
)


class Mlp(step2_mlx.Mlp):
    THREADGROUP = (8, 32, 1)  # 8 columns by 32 tokens, instead of 32 columns by 1

    def linear(self, x, weight):
        tokens, columns = x.shape[0], weight.shape[0]
        return kernel(
            inputs=[x, weight],
            grid=(columns, tokens, 1),
            threadgroup=self.THREADGROUP,
            output_shapes=[(tokens, columns)],
            output_dtypes=[mx.float16],
        )[0]

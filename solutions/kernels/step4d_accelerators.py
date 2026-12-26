"""Step 4d: Apple's own matrix call, which can use the Neural Accelerators in M5 GPUs."""

import mlx.core as mx

from layers import step2_mlx
from solutions.kernels import step4b_one_token

HEADER = """
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
"""

SOURCE = """
    using namespace mpp::tensor_ops;
    typedef dextents<int32_t, 2> size;
    typedef tensor<device T, size, tensor_inline> matrix;
    int width = weight_shape[1], columns = weight_shape[0], tokens = x_shape[0];

    // Describe the three matrices. Metal puts the fastest-changing size first.
    matrix a((device T*)x, size(width, tokens));
    matrix b((device T*)weight, size(width, columns));
    matrix c(out, size(columns, tokens));

    // Make a 64x64 block, adding up the whole width. The second matrix is transposed.
    constexpr auto job = matmul2d_descriptor(64, 64, static_cast<int>(dynamic_extent), false, true);
    matmul2d<job, execution_simdgroups<4>> multiply;

    int token = threadgroup_position_in_grid.y * 64;
    int column = threadgroup_position_in_grid.x * 64;
    auto rows = a.slice(0, token);
    auto weights = b.slice(0, column);
    auto block = c.slice(column, token);
    multiply.run(rows, weights, block);
"""

kernel = mx.fast.metal_kernel(
    name="accelerators", input_names=["x", "weight"], output_names=["out"],
    source=SOURCE, header=HEADER,
)


def linear(x, weight):
    if x.shape[0] < 8:
        return step4b_one_token.linear(x, weight)
    tokens, columns = x.shape[0], weight.shape[0]
    return kernel(
        inputs=[x, weight],
        template=[("T", x.dtype)],
        grid=(-(-columns // 64) * 128, -(-tokens // 64), 1),  # rounded up to whole blocks
        threadgroup=(128, 1, 1),  # 4 SIMD groups of 32 threads
        output_shapes=[(tokens, columns)],
        output_dtypes=[x.dtype],
    )[0]


class Mlp(step2_mlx.Mlp):
    def linear(self, x, weight):
        return linear(x, weight)

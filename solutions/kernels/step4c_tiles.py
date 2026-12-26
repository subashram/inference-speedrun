"""Step 4c: the GPU's 8x8 matrix instructions, working on 32x32 blocks of the output."""

import mlx.core as mx

from solutions.kernels import step4b_one_token

# Tells the compiler to write a short loop out in full. Without it, this kernel is
# 13 times slower: the tiles end up in memory instead of the GPU's registers.
HEADER = """
#define UNROLL _Pragma("clang loop unroll(full)")
"""

SOURCE = """
    // One SIMD group makes a block of SIZE x SIZE numbers, from N x N tiles of 8x8.
    constexpr int N = SIZE / 8;
    uint token = threadgroup_position_in_grid.y * SIZE;
    uint column = threadgroup_position_in_grid.x * SIZE;
    uint width = weight_shape[1], columns = weight_shape[0];
    const device half* a = x + token * width;
    const device half* b = weight + column * width;

    simdgroup_half8x8 total[N][N];
    UNROLL for (int r = 0; r < N; r++)
        UNROLL for (int c = 0; c < N; c++) total[r][c] = simdgroup_half8x8(0);

    for (uint i = 0; i < width; i += 8) {
        simdgroup_half8x8 left[N], right[N];
        UNROLL for (int n = 0; n < N; n++) {
            simdgroup_load(left[n], a + 8 * n * width + i, width);
            simdgroup_load(right[n], b + 8 * n * width + i, width, ulong2(0, 0), true);
        }
        UNROLL for (int r = 0; r < N; r++)
            UNROLL for (int c = 0; c < N; c++)
                simdgroup_multiply_accumulate(total[r][c], left[r], right[c], total[r][c]);
    }

    device half* o = out + token * columns + column;
    UNROLL for (int r = 0; r < N; r++)
        UNROLL for (int c = 0; c < N; c++)
            simdgroup_store(total[r][c], o + 8 * r * columns + 8 * c, columns);
"""

kernel = mx.fast.metal_kernel(
    name="tiles", input_names=["x", "weight"], output_names=["out"], source=SOURCE,
    header=HEADER,
)


class Mlp(step4b_one_token.Mlp):
    SIZE = 32

    def linear(self, x, weight):
        if x.shape[0] < 8:
            return super().linear(x, weight)
        tokens, columns, size = x.shape[0], weight.shape[0], self.SIZE
        extra = -tokens % size  # fill up the last block with zeros, then cut them off
        x = mx.pad(x, ((0, extra), (0, 0)))
        return kernel(
            inputs=[x, weight],
            template=[("SIZE", size)],
            grid=(columns // size * 32, x.shape[0] // size, 1),
            threadgroup=(32, 1, 1),
            output_shapes=[(x.shape[0], columns)],
            output_dtypes=[mx.float16],
        )[0][:tokens]

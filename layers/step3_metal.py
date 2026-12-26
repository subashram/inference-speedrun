"""Step 3: Metal, the simple way. We write the matrix multiply ourselves.

The GPU starts one thread for every number in the output. Each thread multiplies
one row of x by one row of the weights and adds up the result. It is correct and
easy to read, and it ignores nearly everything that makes GPUs fast.

MLX still does the setup here (compiling, buffers, starting the job), and the small
steps between multiplies. That keeps the focus on the part that takes the time.
"""

import mlx.core as mx

from layers import step2_mlx

# The body of a Metal function. MLX adds the signature: x, weight and out are
# pointers to GPU memory, and weight_shape holds the size of the weight array.
SOURCE = """
    uint column = thread_position_in_grid.x;   // which output number
    uint token = thread_position_in_grid.y;    // which token
    uint width = weight_shape[1];

    float total = 0;
    for (uint i = 0; i < width; i++) {
        total += float(x[token * width + i]) * float(weight[column * width + i]);
    }
    out[token * weight_shape[0] + column] = half(total);
"""

kernel = mx.fast.metal_kernel(
    name="simple_linear", input_names=["x", "weight"], output_names=["out"], source=SOURCE
)


class Mlp(step2_mlx.Mlp):
    """Everything from step 2, with our own matrix multiply swapped in."""

    def linear(self, x, weight):
        tokens, columns = x.shape[0], weight.shape[0]
        return kernel(
            inputs=[x, weight],
            grid=(columns, tokens, 1),  # one thread per output number
            threadgroup=(32, 1, 1),  # threads that run side by side
            output_shapes=[(tokens, columns)],
            output_dtypes=[mx.float16],
        )[0]

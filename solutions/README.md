---
---

# Solutions

**Spoilers.** Have a go at each step in [Tune 2](../tune/2-the-kv-cache.md), [3](../tune/3-smaller-numbers.md) and [4](../tune/4-closing-the-gap.md) before you look.

Each file changes one thing from the one it's compared with, so compare two files to see the step:

```bash
diff engines/001_last_logits.py solutions/002_kv_cache.py
```

Real weights, on an M5 Max:

| Solution | Against | Speedup | Clock | Keep? |
|---|---|---|---|---|
| [002_kv_cache](002_kv_cache.py) | 001 | 6.53x | 0.92 s | Yes |
| [003_sixteen_bit_slow](003_sixteen_bit_slow.py) | 002 | 0.84x | 1.09 s | No, it's slower |
| [004_sixteen_bit](004_sixteen_bit.py) | 002 | 1.40x | 0.65 s | Yes |
| [005_four_bit](005_four_bit.py) | 004 | 1.04x | 0.63 s | No, it writes worse |
| [006_eight_bit](006_eight_bit.py) | 004 | 1.02x, unclear | 0.64 s | For the memory |
| [007_fast_attention](007_fast_attention.py) | 002 | 1.27x | 0.74 s | Yes |
| [008_fast_norm_and_rope](008_fast_norm_and_rope.py) | 007 | 1.26x | 0.57 s | Yes |
| [009_never_wait](009_never_wait.py) | 008 | 0.99x, unclear | 0.58 s | Yes, for chat |
| [010_room_to_grow](010_room_to_grow.py) | 009 | 1.21x | 0.48 s | Yes |
| [011_all_together](011_all_together.py) | 010 | 2.15x | 0.23 s | Yes |
| [012_eight_bit_again](012_eight_bit_again.py) | 011 | 1.00x, unclear | 0.23 s | For the memory |
| [013_own_kernel](013_own_kernel.py) | 011 | 1.00x, unclear | 0.23 s | To show it can be done |

007 goes back to 002's 32-bit weights, so that its output can be checked exactly.

They run like any other engine:

```bash
uv run run.py solutions/011_all_together "Why is the sky blue?"
```

## Kernels

For [Build 1](../build/1-your-first-kernel.md) and [2](../build/2-matrix-hardware.md). Eight MLP steps on an M5 Max:

| Kernel | 1 token | 2,048 tokens |
|---|---|---|
| [Step 3](../layers/step3_metal.py), where you start | 2.58 ms | 338 ms |
| [4a, four at once](kernels/step4a_four_at_once.py) | 1.23 ms | 59.5 ms |
| [4b, one token](kernels/step4b_one_token.py) | 0.61 ms | uses 4a |
| [4c, tiles](kernels/step4c_tiles.py) | uses 4b | 25.0 ms |
| [4d, accelerators](kernels/step4d_accelerators.py) | uses 4b | 6.34 ms |
| MLX, for comparison | 0.60 ms | 6.41 ms |

Solution 013 uses 4d inside the full engine.

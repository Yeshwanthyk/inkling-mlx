"""Measure warmed MLX GPU streaming bandwidth and FP16 GEMM throughput."""
import json
import statistics
import time

import mlx.core as mx


def sample(operation):
    result = []
    for _ in range(8):
        start = time.perf_counter()
        a = operation()
        mx.eval(a)
        result.append(time.perf_counter() - start)
    return result[2:]


mx.set_default_device(mx.gpu)
n = 64 * 1024**2
x = mx.random.uniform(shape=(n,), dtype=mx.float16)
d = 4096
a = mx.random.uniform(shape=(d, d), dtype=mx.float16)
b = mx.random.uniform(shape=(d, d), dtype=mx.float16)
mx.eval(x, a, b)
copy = sample(lambda: mx.abs(x - 0.5))
gemm = sample(lambda: a @ b)
print(json.dumps(dict(stream_gb_s=[round(4*n/s/1e9, 1) for s in copy],
                      gemm_tflops=[round(2*d**3/s/1e12, 2) for s in gemm],
                      stream_median_gb_s=round(4*n/statistics.median(copy)/1e9, 1),
                      gemm_median_tflops=round(2*d**3/statistics.median(gemm)/1e12, 2))))

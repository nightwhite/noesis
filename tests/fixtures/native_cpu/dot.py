"""Exercise the actual emitted Stage-2 kernel, including a full vector and tail."""
import ctypes as c
import sys

dot = c.CDLL(sys.argv[1]).noesis_f32_dot
dot.restype = c.c_float
dot.argtypes = [c.POINTER(c.c_float), c.c_size_t] * 2
for n in (4, 0, 67):
    a = (c.c_float * n)(*(i + 1 for i in range(n)))
    b = (c.c_float * n)(*(i + 5 for i in range(n)))
    expected = sum((i + 1) * (i + 5) for i in range(n))
    actual = dot(a, n, b, n)
    if actual != expected:
        raise AssertionError(f"dot({n}) = {actual}, expected {expected}")

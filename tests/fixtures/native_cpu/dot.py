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

# A deliberate rounding witness (not a general numerical-accuracy bound):
# scalar f32 additions lose each single 1 after 2**24; the 16-lane reduction
# groups them first. This proves capable hosts really execute the fast path.
n = 67
a = (c.c_float * n)(2**24, *([1] * (n - 1)))
b = (c.c_float * n)(*([1] * n))
expected = 16777280.0 if sys.argv[2] == "vector" else 16777216.0
actual = dot(a, n, b, n)
assert actual == expected, f"{sys.argv[2]} reduction witness: {actual} != {expected}"

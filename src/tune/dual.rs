//! Exact Forward-Mode Dual Numbers (`Dual64`) with Total-Arithmetic Finite Guards.
//!
//! A dual number `x = val + dot * ε` (with `ε² = 0`) propagates both the primal
//! value (`val`) and the exact directional derivative (`dot = dx/dt`) through any
//! smooth arithmetic, trigonometric, exponential, clamping, or branchless select
//! computation in a single forward pass.
//!
//! All operations apply safe finite guards matching [`crate::ir::sanitize_f64`] so
//! singularities (such as `div` by zero, `sqrt(<= 0)`, or extreme `exp`) never
//! produce `NaN` or `Inf` gradients that could destabilize optimization.

use std::fmt;
use std::ops::{Add, AddAssign, Div, Mul, MulAssign, Neg, Sub, SubAssign};

use crate::ir::sanitize_f64;

/// Forward-mode dual number `val + dot * ε` (`ε² = 0`) over IEEE-754 `f64`.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Dual64 {
    /// Primal value `f(x)`.
    pub val: f64,
    /// Tangent / directional derivative `f'(x) * x_dot`.
    pub dot: f64,
}

impl Dual64 {
    /// Creates a new sanitized dual number `(val, dot)`.
    #[inline]
    pub fn new(val: f64, dot: f64) -> Self {
        Self {
            val: sanitize_f64(val),
            dot: sanitize_f64(dot),
        }
    }

    /// Creates a constant dual number `(val, 0.0)`.
    #[inline]
    pub fn constant(val: f64) -> Self {
        Self {
            val: sanitize_f64(val),
            dot: 0.0,
        }
    }

    /// Creates an active differentiated variable `(val, 1.0)`.
    #[inline]
    pub fn variable(val: f64) -> Self {
        Self {
            val: sanitize_f64(val),
            dot: 1.0,
        }
    }

    /// Dual zero `(0.0, 0.0)`.
    #[inline]
    pub const fn zero() -> Self {
        Self { val: 0.0, dot: 0.0 }
    }

    /// Dual one `(1.0, 0.0)`.
    #[inline]
    pub const fn one() -> Self {
        Self { val: 1.0, dot: 0.0 }
    }

    /// Sanitizes both `val` and `dot` into the finite total-arithmetic domain.
    #[inline]
    pub fn sanitize(self) -> Self {
        Self::new(self.val, self.dot)
    }

    /// Exact addition: `(a + b)' = a' + b'`.
    #[inline]
    #[allow(clippy::should_implement_trait)]
    pub fn add(self, rhs: Self) -> Self {
        let val = self.val + rhs.val;
        if !val.is_finite() {
            return Self {
                val: sanitize_f64(val),
                dot: 0.0,
            };
        }
        Self::new(val, self.dot + rhs.dot)
    }

    /// Exact subtraction: `(a - b)' = a' - b'`.
    #[inline]
    #[allow(clippy::should_implement_trait)]
    pub fn sub(self, rhs: Self) -> Self {
        let val = self.val - rhs.val;
        if !val.is_finite() {
            return Self {
                val: sanitize_f64(val),
                dot: 0.0,
            };
        }
        Self::new(val, self.dot - rhs.dot)
    }

    /// Exact product rule: `(a * b)' = a' * b + a * b'`.
    #[inline]
    #[allow(clippy::should_implement_trait)]
    pub fn mul(self, rhs: Self) -> Self {
        let val = self.val * rhs.val;
        if !val.is_finite() {
            return Self {
                val: sanitize_f64(val),
                dot: 0.0,
            };
        }
        let dot = self.dot.mul_add(rhs.val, self.val * rhs.dot);
        Self::new(val, dot)
    }

    /// Exact quotient rule with total-arithmetic zero guard:
    /// `(a / b)' = (a' - (a / b) * b') / b`, returning `(0, 0)` when `b == 0`.
    #[inline]
    #[allow(clippy::should_implement_trait)]
    pub fn div(self, rhs: Self) -> Self {
        if rhs.val == 0.0 {
            return Self::zero();
        }
        let val = self.val / rhs.val;
        if !val.is_finite() {
            return Self {
                val: sanitize_f64(val),
                dot: 0.0,
            };
        }
        let dot = (self.dot - val * rhs.dot) / rhs.val;
        Self::new(val, dot)
    }

    /// Exact fused multiply-add: `(a * b + c)' = a' * b + a * b' + c'`.
    #[inline]
    pub fn fma(self, b: Self, c: Self) -> Self {
        let val = self.val.mul_add(b.val, c.val);
        if !val.is_finite() {
            return Self {
                val: sanitize_f64(val),
                dot: 0.0,
            };
        }
        let dot = self.dot.mul_add(b.val, self.val.mul_add(b.dot, c.dot));
        Self::new(val, dot)
    }

    /// Exact unary negation: `(-a)' = -a'`.
    #[inline]
    #[allow(clippy::should_implement_trait)]
    pub fn neg(self) -> Self {
        Self::new(-self.val, -self.dot)
    }

    /// Exact absolute value with zero Clarke subgradient at `0.0`:
    /// `|a|' = sign(a) * a'` (`0` at `a == 0`).
    #[inline]
    pub fn abs(self) -> Self {
        let val = self.val.abs();
        let dot = if self.val > 0.0 {
            self.dot
        } else if self.val < 0.0 {
            -self.dot
        } else {
            0.0
        };
        Self::new(val, dot)
    }

    /// Total square root `sqrt(max(0, x))` with safe singularity guard at `x <= 0`:
    /// `sqrt(x)' = x' / (2 * sqrt(x))` for `x > 0`, else `(0, 0)`.
    #[inline]
    pub fn sqrt(self) -> Self {
        if self.val <= 0.0 {
            return Self::zero();
        }
        let s = self.val.sqrt();
        if s == 0.0 || !s.is_finite() {
            return Self::new(s, 0.0);
        }
        Self::new(s, self.dot / (2.0 * s))
    }

    /// Exact sine: `sin(x)' = cos(x) * x'`.
    #[inline]
    pub fn sin(self) -> Self {
        let (s, c) = self.val.sin_cos();
        Self::new(s, c * self.dot)
    }

    /// Exact cosine: `cos(x)' = -sin(x) * x'`.
    #[inline]
    pub fn cos(self) -> Self {
        let (s, c) = self.val.sin_cos();
        Self::new(c, -s * self.dot)
    }

    /// Exact hyperbolic tangent: `tanh(x)' = (1 - tanh(x)²) * x'`.
    #[inline]
    pub fn tanh(self) -> Self {
        let t = self.val.tanh();
        let sech2 = 1.0 - t * t;
        Self::new(t, sech2 * self.dot)
    }

    /// Smooth exponential `exp(x)` with overflow guard (`x > 700` saturated):
    /// `exp(x)' = exp(x) * x'`.
    #[inline]
    pub fn exp(self) -> Self {
        if self.val > 700.0 {
            return Self::new(700.0_f64.exp(), 0.0);
        }
        if self.val < -700.0 {
            return Self::zero();
        }
        let e = self.val.exp();
        if !e.is_finite() {
            return Self {
                val: sanitize_f64(e),
                dot: 0.0,
            };
        }
        Self::new(e, e * self.dot)
    }

    /// `!N1` total-arithmetic clamped exponential `exp(clamp(x, -80, 80))`.
    #[inline]
    pub fn exp_total(self) -> Self {
        if self.val < -80.0 {
            return Self::new((-80.0_f64).exp(), 0.0);
        }
        if self.val > 80.0 {
            return Self::new(80.0_f64.exp(), 0.0);
        }
        let e = self.val.exp();
        let dot = if self.val == -80.0 || self.val == 80.0 {
            0.5 * e * self.dot
        } else {
            e * self.dot
        };
        Self::new(e, dot)
    }

    /// Exact minimum with symmetric subgradient at ties:
    /// `min(a, b)` selects the smaller operand's tangent (`0.5 * (a' + b')` on exact tie).
    #[inline]
    pub fn min(self, rhs: Self) -> Self {
        if self.val < rhs.val {
            self.sanitize()
        } else if rhs.val < self.val {
            rhs.sanitize()
        } else {
            Self::new(self.val, 0.5 * (self.dot + rhs.dot))
        }
    }

    /// Exact maximum with symmetric subgradient at ties:
    /// `max(a, b)` selects the larger operand's tangent (`0.5 * (a' + b')` on exact tie).
    #[inline]
    pub fn max(self, rhs: Self) -> Self {
        if self.val > rhs.val {
            self.sanitize()
        } else if rhs.val > self.val {
            rhs.sanitize()
        } else {
            Self::new(self.val, 0.5 * (self.dot + rhs.dot))
        }
    }

    /// Exact clamp of `self` to `[lo, hi]` (automatically orders bounds if `lo > hi`
    /// to match `NirInterp` semantics). Derivatives propagate through active bounds.
    #[inline]
    pub fn clamp(self, lo: Self, hi: Self) -> Self {
        let (min_b, max_b) = if lo.val <= hi.val { (lo, hi) } else { (hi, lo) };
        if self.val < min_b.val {
            min_b.sanitize()
        } else if self.val > max_b.val {
            max_b.sanitize()
        } else if self.val == min_b.val && min_b.val == max_b.val {
            Self::new(min_b.val, 0.5 * (min_b.dot + max_b.dot))
        } else if self.val == min_b.val {
            Self::new(min_b.val, 0.5 * (self.dot + min_b.dot))
        } else if self.val == max_b.val {
            Self::new(max_b.val, 0.5 * (self.dot + max_b.dot))
        } else {
            self.sanitize()
        }
    }

    /// Branchless select `cond ? on_true : on_false`, propagating the active branch's tangent.
    #[inline]
    pub fn sel(cond: bool, on_true: Self, on_false: Self) -> Self {
        if cond {
            on_true.sanitize()
        } else {
            on_false.sanitize()
        }
    }

    /// Exact power `self.pow(exp)` with total-arithmetic guards for negative bases.
    #[inline]
    pub fn pow(self, exp: Self) -> Self {
        if self.val < 0.0 && exp.val.fract() != 0.0 {
            return Self::zero();
        }
        let val = self.val.powf(exp.val);
        if !val.is_finite() {
            return Self {
                val: sanitize_f64(val),
                dot: 0.0,
            };
        }
        let dot = if self.val > 0.0 {
            let term_base = if self.dot == 0.0 {
                0.0
            } else {
                exp.val * self.val.powf(exp.val - 1.0) * self.dot
            };
            let term_exp = if exp.dot == 0.0 {
                0.0
            } else {
                val * self.val.ln() * exp.dot
            };
            term_base + term_exp
        } else if self.val == 0.0 {
            if exp.dot == 0.0 && exp.val == 1.0 {
                self.dot
            } else {
                0.0
            }
        } else {
            // Negative base with integer exponent
            if self.dot == 0.0 {
                0.0
            } else {
                exp.val * self.val.powf(exp.val - 1.0) * self.dot
            }
        };
        Self::new(val, dot)
    }

    /// Exact four-quadrant arctangent `atan2(self, x)`:
    /// `atan2(y, x)' = (x * y' - y * x') / (x² + y²)`.
    #[inline]
    pub fn atan2(self, x: Self) -> Self {
        let val = self.val.atan2(x.val);
        let denom = x.val.mul_add(x.val, self.val * self.val);
        if denom == 0.0 || !denom.is_finite() {
            return Self::new(val, 0.0);
        }
        let num = x.val.mul_add(self.dot, -(self.val * x.dot));
        Self::new(val, num / denom)
    }

    /// Piecewise-constant floor `floor(x)` (zero tangent almost everywhere).
    #[inline]
    pub fn floor(self) -> Self {
        Self::new(self.val.floor(), 0.0)
    }

    /// Truncating remainder `a % b` with almost-everywhere derivative `a' - trunc(a/b) * b'`.
    #[inline]
    #[allow(clippy::should_implement_trait)]
    pub fn rem(self, rhs: Self) -> Self {
        if rhs.val == 0.0 {
            return Self::zero();
        }
        let val = self.val % rhs.val;
        if !val.is_finite() {
            return Self {
                val: sanitize_f64(val),
                dot: 0.0,
            };
        }
        let q = (self.val / rhs.val).trunc();
        let dot = if q.is_finite() {
            self.dot - q * rhs.dot
        } else {
            0.0
        };
        Self::new(val, dot)
    }

    /// Euclidean floor-modulo in `[0, |b|)` matching `!N1` `M` semantics.
    #[inline]
    pub fn euclid_mod(self, rhs: Self) -> Self {
        let m = rhs.val.abs();
        if m == 0.0 {
            return Self::zero();
        }
        let mut r = self.val.rem_euclid(m);
        if r >= m {
            r = 0.0;
        }
        let q = (self.val / m).floor();
        let dm = rhs.val.signum() * rhs.dot;
        let dot = if q.is_finite() {
            self.dot - q * dm
        } else {
            0.0
        };
        Self::new(r, dot)
    }
}

impl fmt::Display for Dual64 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "({} + {}ε)", self.val, self.dot)
    }
}

impl Add for Dual64 {
    type Output = Self;
    #[inline]
    fn add(self, rhs: Self) -> Self {
        Dual64::add(self, rhs)
    }
}

impl Add<f64> for Dual64 {
    type Output = Self;
    #[inline]
    fn add(self, rhs: f64) -> Self {
        Dual64::add(self, Dual64::constant(rhs))
    }
}

impl AddAssign for Dual64 {
    #[inline]
    fn add_assign(&mut self, rhs: Self) {
        *self = Dual64::add(*self, rhs);
    }
}

impl Sub for Dual64 {
    type Output = Self;
    #[inline]
    fn sub(self, rhs: Self) -> Self {
        Dual64::sub(self, rhs)
    }
}

impl Sub<f64> for Dual64 {
    type Output = Self;
    #[inline]
    fn sub(self, rhs: f64) -> Self {
        Dual64::sub(self, Dual64::constant(rhs))
    }
}

impl SubAssign for Dual64 {
    #[inline]
    fn sub_assign(&mut self, rhs: Self) {
        *self = Dual64::sub(*self, rhs);
    }
}

impl Mul for Dual64 {
    type Output = Self;
    #[inline]
    fn mul(self, rhs: Self) -> Self {
        Dual64::mul(self, rhs)
    }
}

impl Mul<f64> for Dual64 {
    type Output = Self;
    #[inline]
    fn mul(self, rhs: f64) -> Self {
        Dual64::mul(self, Dual64::constant(rhs))
    }
}

impl MulAssign for Dual64 {
    #[inline]
    fn mul_assign(&mut self, rhs: Self) {
        *self = Dual64::mul(*self, rhs);
    }
}

impl Div for Dual64 {
    type Output = Self;
    #[inline]
    fn div(self, rhs: Self) -> Self {
        Dual64::div(self, rhs)
    }
}

impl Div<f64> for Dual64 {
    type Output = Self;
    #[inline]
    fn div(self, rhs: f64) -> Self {
        Dual64::div(self, Dual64::constant(rhs))
    }
}

impl Neg for Dual64 {
    type Output = Self;
    #[inline]
    fn neg(self) -> Self {
        Dual64::neg(self)
    }
}

# Calculation

The public calculation API provides the scaled angular mean and the three
finite-difference operators used for the four finite-dimensional real map
types.

| Function | Map type | Result |
| :--- | :--- | :--- |
| `scaled_mean` | $\mathbb R^2\times(0,\infty)\to\mathbb R$ | scalar or broadcast array |
| `derivative` | $\mathbb R\to\mathbb R$ or $\mathbb R\to\mathbb R^m$ | scalar or vector |
| `gradient` | $\mathbb R^n\to\mathbb R$ | vector of shape `(n,)` |
| `jacobian` | $\mathbb R^n\to\mathbb R^m$ | matrix of shape `(m, n)` |

Each differentiation operator samples the center once. For `derivative` the other two
samples are at \(x\pm h\). For `gradient` and `jacobian` they are at
\(x\pm h_j e_j\) for each coordinate vector \(e_j\), giving \(2n+1\)
sample points in dimension \(n\). If `h` is omitted, the backend chooses
`eps(dtype)**(1/3) * max(1, abs(x))`; gradients and Jacobians use a separate
step for each coordinate. An explicit `h` must be a concrete, finite, positive
real scalar and is validated before the callback is evaluated. Values that are
positive but too small or too large to form distinct, finite samples at `x`
are rejected as well when `x` is concrete. Under JAX transformations, a
traced `x` cannot be inspected before execution, so an ineffective sample may
instead appear as a non-finite result.
An explicit step only slightly larger than the spacing between adjacent
floating-point numbers can still have poor accuracy: its represented
displacement may differ substantially from `h`. Prefer the automatic step
unless a problem-specific step has been checked.

Distinct inputs can still give identical function values. In float64 the
constant below is large enough to hide the change in \(x^2\) at the default
step. When you control the callback, omit additive constants before sampling.

```python
import specular

print(specular.derivative(lambda x: 1e12 + x * x, 1.0))  # 0.0
print(specular.derivative(lambda x: x * x, 1.0))         # about 2.0
```

## Examples

The scaled angular mean is evaluated elementwise by the selected backend.
Its `sigma` argument is a concrete, finite, positive scalar. It represents
the defining rescaling

\[
\mathcal C_\sigma(\alpha,\beta)
=\sigma\mathcal C(\alpha/\sigma,\beta/\sigma),
\]

and its floating-point range and return type follow the selected backend.
Inputs are promoted to the calculation dtype before arithmetic. Scale-safe
formulas recover representable results when the intermediate quotients or
unscaled mean would overflow or underflow.
Under JAX transformations, `alpha` and `beta` may be traced while `sigma`
must remain static. The exact diagonal and antidiagonal identities
\(\mathcal C_\sigma(\alpha,\alpha)=\alpha\) and
\(\mathcal C_\sigma(\alpha,-\alpha)=0\) are preserved even when the direct
rescaling would overflow or underflow. Final results remain limited by the
selected backend dtype's representable range and, for JAX, device handling
of subnormal numbers.

### Scaled angular mean

```python
import specular

print(specular.scaled_mean(1.0, -0.5, sigma=2.0))

a, b = 1e16, -1e16 + 2.0
print(a + b)  # 2.0
print(specular.scaled_mean(a, b, sigma=1e17))  # about 0.990099 in float64
```

In float64, `a / 1e17 + b / 1e17` evaluates to about
\(2.78\times10^{-17}\), while `(a + b) / 1e17` gives \(2\times10^{-17}\).
NumPy and Numba use the original sum to retain this difference. In float32
the two input magnitudes already round to the same value. Enable
[JAX 64-bit mode](backends.md#backend-behavior) before creating such inputs.

### Vector derivative

For a vector-valued function of one variable, `derivative` returns a vector.

```python
import numpy as np
import specular

f = lambda x: np.array([x, x * x])
print(specular.derivative(f, 2.0))
```

### Gradient

Each entry approximates a coordinate derivative. The existence of these
derivatives alone does not imply a
[specular differential](mathematical-background.md#relation-to-the-package).

```python
import numpy as np
import specular

f = lambda x: np.sum(x * x)
print(specular.gradient(f, [1.0, 2.0, 3.0]))
```

### Jacobian

```python
import numpy as np
import specular

f = lambda x: np.array([x[0] + 2 * x[1], 3 * x[0] - x[1]])
print(specular.jacobian(f, [1.0, 2.0]))
```

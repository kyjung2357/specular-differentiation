# Scalar ODE



!!! info paper "Paper"



    --8<-- "README.md:ref-ellipse-ode"



The scripts reproduce the paper's seven numerical figures and four tables.
They write EPS, PDF, and PNG figures to `examples/ode/figures/` and the
tables and supporting data to `examples/ode/tables/`. The geometric diagram
is maintained separately.



!!! note "SE2, SE3, and SE4 on this page"



    These labels refer to second-, third-, and fourth-order configurations of the specular ellipse method.

    SE2 fixes `sigma_n=1`. SE3 uses the cancelling scale when elliptic
    malleability holds at the left endpoint. Pure SE4 requires elliptic
    malleability at both endpoints and strictly opposite signs for \(A\)
    and \(C\) at the current trial. SE3 and pure SE4 each use scale 1
    when their respective conditions fail. Prescribed vanishing scales
    are labeled separately.

    SE2 here is `ellipse_scheme(..., sigma_n=1)`, equivalent to `euler_scheme_5`.
    The two-step method `euler_scheme_2` has a different recurrence.



The SE4 time-stepping experiments use `fourth_order=True`.
The [`auto=True` mode](../../user-guide/ode.md#automatic-scale-selection-modes)
also allows an SE3 fallback, which would change the comparison.

Each field callback takes a vector `[t, u]`. The solver takes
`floor((T - t_0) / h)` steps of length `h`. Compare the numerical and exact
solutions at the stored nodes, since the last node can precede `T`.



Run the following commands in order from the repository root.



```bash

pip install -e ".[dev]"

python examples/ode/generate_all.py

python examples/ode/check_reproduction.py

```



To regenerate one experiment, run its script, for example
`python examples/ode/ellipse_exactness.py`. The checker reads the generated
TXT files and compares them with saved reference values or analytical
predictions. It writes `examples/ode/tables/reproduction_check.txt`.
See the [example README](https://github.com/kyjung2357/specular-differentiation/blob/main/examples/ode/README.md)
for the parameters, tolerances, and sources of the reference data.



Each table has a plain-text file `<stem>.txt` and a LaTeX file
`<stem>_latex.txt`. Each script below produces both files.



| Manuscript table | Output stem | Python source |
| :--- | :--- | :--- |
| Endpoint slope choices | `method_choices` | [`method_choices.py`](https://github.com/kyjung2357/specular-differentiation/blob/main/examples/ode/method_choices.py) |
| Ellipse errors and ratios to machine epsilon | `ellipse_exactness_errors` | [`ellipse_exactness.py`](https://github.com/kyjung2357/specular-differentiation/blob/main/examples/ode/ellipse_exactness.py) |
| Pendulum scales and cancellation residuals | `pendulum_scale` | [`pendulum_fourth_order.py`](https://github.com/kyjung2357/specular-differentiation/blob/main/examples/ode/pendulum_fourth_order.py) |
| Tanh scales and errors at selected nodes | `tanh_fallback_samples` | [`tanh_fallback.py`](https://github.com/kyjung2357/specular-differentiation/blob/main/examples/ode/tanh_fallback.py) |



The order statements below are numerical observations for the stated problems.

The [ODE guide](../../user-guide/ode.md#automatic-scale-selection-modes) summarizes the hypotheses required by the convergence results.



## Exact tracing



For



\[
u'=-\frac{b^2(t-p)}{a^2u},\qquad u(t)=b\sqrt{1-\left(\frac{t-p}{a}\right)^2},
\]



the fitted scale is \(\sigma_n=b/a\).

The two panels use \(p=2.25\), \(h=0.3\), and \((a,b)=(2.26,2.26)\) or \((2.26,1.5)\).

The fitted SE trajectory reaches the exact ellipse at every mesh point, subject to the unique admissible implicit update assumed by the exactness result; CN does not.



![Exact tracing on a circle and an ellipse](../../figures/ode/ellipse_exactness.png)



[Python source](https://github.com/kyjung2357/specular-differentiation/blob/main/examples/ode/ellipse_exactness.py)
· [PDF figure](https://github.com/kyjung2357/specular-differentiation/blob/main/examples/ode/figures/ellipse_exactness.pdf)



## Vanishing scales



For \(u'=u^{-1}\), \(u(0)=1\), on \([0,1]\), the script compares \(\sigma_n=1\) and \(\sigma_n=h^p\) with \(p\in\{1/2,1,2,3,4\}\), together with CN, RK3, RK4, and the fourth-order implicit two-point Hermite formula (IH4).

The higher orders visible for the vanishing scales follow a direct estimate for this particular equation; they are not general SE3 guarantees.

At the smallest errors, roundoff and nonlinear-solver tolerances become visible.



![Maximum global errors for the inverse equation](../../figures/ode/inverse_equation_small_scale.png)



[Python source](https://github.com/kyjung2357/specular-differentiation/blob/main/examples/ode/inverse_equation_small_scale.py)
· [PDF figure](https://github.com/kyjung2357/specular-differentiation/blob/main/examples/ode/figures/inverse_equation_small_scale.pdf)



## Optimal scales for a normalized pendulum branch



The normalized positive-velocity phase equation is



\[
\frac{du}{d\xi}=-\frac{\sin(\theta\xi)}{\theta u},\qquad 0\leq\xi\leq0.8.
\]



The four panels compare SE2, the pointwise SE3 selector, the two-endpoint SE4 selector, RK4, and IH4 for \(\theta=1,0.25,0.1,0.01\).

This is a normalized phase equation, not the original time-domain pendulum.

The curves compare accuracy at the same step size, not at the same runtime or number of field evaluations.

Both SE3 and SE4 start with a scale-one fallback. The scale table for
`h=0.01` omits this first step and covers `n=1,...,79`. The residuals
use the accepted numerical endpoints and the scale from the last
fixed-point update of each step.



![Maximum global errors for normalized pendulum branches](../../figures/ode/pendulum_fourth_order_se4_fallback.png)



[Python source](https://github.com/kyjung2357/specular-differentiation/blob/main/examples/ode/pendulum_fourth_order.py)
· [PDF figure](https://github.com/kyjung2357/specular-differentiation/blob/main/examples/ode/figures/pendulum_fourth_order_se4_fallback.pdf)



## Defect cancellation for quadratic decay



For \(u'=-u^2\), \(u(0)=1\), the two panels plot the absolute pointwise defect used by SE3 and the absolute two-endpoint defect used by SE4.

The exact states at \(n=0,1,2\), with \(h=0.3\), are used so that the marked scales show the intended cancellation directly rather than accumulated global error.



![Pointwise and two-endpoint defect cancellation](../../figures/ode/quadratic_decay_defect_cancellation.png)



[Python source](https://github.com/kyjung2357/specular-differentiation/blob/main/examples/ode/quadratic_decay_defect_cancellation.py)
· [PDF figure](https://github.com/kyjung2357/specular-differentiation/blob/main/examples/ode/figures/quadratic_decay_defect_cancellation.pdf)



## Convergence for quadratic decay



For the same quadratic decay problem on \([0,1]\), the maximum global errors show the expected second-order behavior of CN and SE2, third-order behavior of SE3 and RK3, and fourth-order behavior of SE4, RK4, and IH4.

Unlike the pendulum illustration, this problem supplies a clean instance of the uniform branch assumptions used by the fourth-order convergence theorem.



![Maximum global errors for quadratic decay](../../figures/ode/quadratic_decay_convergence.png)



[Python source](https://github.com/kyjung2357/specular-differentiation/blob/main/examples/ode/quadratic_decay_convergence.py)
· [PDF figure](https://github.com/kyjung2357/specular-differentiation/blob/main/examples/ode/figures/quadratic_decay_convergence.pdf)



## SE3 fallback for the tanh solution



For \(u'=1-u^2\), \(u(0)=0\), the exact solution is \(u(t)=\tanh t\).

The panels show the selected scales and absolute nodal errors on \([0,2]\).
For \(h=0.1,0.01,0.001\), SE3 uses scale 1 for the first 7, 66, and 659
steps, respectively, before the left-endpoint condition permits the
cancelling scale. These intervals end at \(0.7,0.66,0.659\), close to
\(t_\ast=\operatorname{arctanh}(1/\sqrt{3})\approx0.65848\).
The fallback interval persists as the mesh is refined, and the observed
global order is about two.



![SE3 fallback scales and absolute errors for the tanh solution](../../figures/ode/tanh_fallback_panels_decades.png)



[Python source](https://github.com/kyjung2357/specular-differentiation/blob/main/examples/ode/tanh_fallback.py)
· [PDF figure](https://github.com/kyjung2357/specular-differentiation/blob/main/examples/ode/figures/tanh_fallback_panels_decades.pdf)



The table samples the nodes on either side of \(t_\ast\) and uses dashes
at \(t_\ast\) itself, which lies between nodes. The script computes the
scale at \(t=2\) solely for this table, without taking another step.
Run `python examples/ode/tanh_fallback.py --compare` to include pure SE4
alongside SE3.



## Diverging scales



For \(u'=1-u^2\), each \(h\) uses a separately selected exact endpoint pair from the large-scale boundary case.

The figure compares fixed scales \(\sigma_n=1,3,10\), the diverging scale \(\sigma_n=h^{-1}\), and CN.

It is a one-step experiment, not a global-convergence plot: the fixed scales exhibit third-order one-step error here, while \(h^{-1}\) and CN exhibit fifth-order one-step error.



![One-step errors for fixed and diverging scales](../../figures/ode/autonomous_large_scale.png)



[Python source](https://github.com/kyjung2357/specular-differentiation/blob/main/examples/ode/autonomous_large_scale.py)
· [PDF figure](https://github.com/kyjung2357/specular-differentiation/blob/main/examples/ode/figures/autonomous_large_scale.pdf)

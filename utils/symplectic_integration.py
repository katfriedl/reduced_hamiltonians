from torchdiffeq._impl.odeint import _check_inputs, _flat_to_shape
from torchdiffeq._impl.solvers import FixedGridODESolver
import torch


class StrangSplitting(FixedGridODESolver):
    """Symplectic integrator using Strang splitting for extended phase space [q, p, x, y]."""

    order = 2
    
    def __init__(self, func, y0, rtol=1e-7, atol=1e-9, **options):
        self.w = options.pop('w', 20.0)
        super().__init__(func=func, y0=y0, rtol=rtol, atol=atol, **options)

    def _split_state(self, u):
        n = u.shape[-1] // 4
        return torch.split(u, n, dim=-1)

    def _phi_1(self, func, t0, dt, u):
        q, p, x, y = self._split_state(u)
        dq, dy = torch.split(func(t0, torch.cat([q, y], dim=-1)), q.shape[-1], dim=-1)
        dHdq = -dy
        dHdy = dq

        return torch.cat([q, p - dt * dHdq, x + dt * dHdy, y], dim=-1)

    def _phi_2(self, func, t0, dt, u):
        q, p, x, y = self._split_state(u)
        dx, dp = torch.split(func(t0, torch.cat([x, p], dim=-1)), q.shape[-1], dim=-1)
        dHdx = -dp
        dHdp = dx

        return torch.cat([q + dt * dHdp, p, x, y - dt * dHdx], dim=-1)

    def _phi_3(self, func, t0, dt, u):
        q, p, x, y = self._split_state(u)
        theta = 2 * self.w * dt
        c, s = torch.cos(theta), torch.sin(theta)

        dqx = q - x
        dpy = p - y

        r1 = c * dqx + s * dpy
        r2 = -s * dqx + c * dpy

        return torch.cat([
            0.5 * (q + x + r1),
            0.5 * (p + y + r2),
            0.5 * (q + x - r1),
            0.5 * (p + y - r2)
        ], dim=-1)

    def _step_func(self, func, t0, dt, t1, u0):
        u = self._phi_1(func, t0, dt / 2, u0)
        u = self._phi_2(func, t0, dt / 2, u)
        u = self._phi_3(func, t0, dt, u)
        u = self._phi_2(func, t0, dt / 2, u)
        u = self._phi_1(func, t0, dt / 2, u)
        return u - u0, None

SOLVERS = {
    "strang": StrangSplitting,
}


def symp_odeint(func, y0, t, *, rtol=1e-7, atol=1e-9, method=None, options=None, event_fn=None):
    """Integrate a system of ordinary differential equations.

    Solves the initial value problem for a non-stiff system of first order ODEs:
        ```
        dy/dt = func(t, y), y(t[0]) = y0
        ```
    where y is a Tensor or tuple of Tensors of any shape.

    Output dtypes and numerical precision are based on the dtypes of the inputs `y0`.

    Args:
        func: Function that maps a scalar Tensor `t` and a Tensor holding the state `y`
            into a Tensor of state derivatives with respect to time. Optionally, `y`
            can also be a tuple of Tensors.
        y0: N-D Tensor giving starting value of `y` at time point `t[0]`. Optionally, `y0`
            can also be a tuple of Tensors.
        t: 1-D Tensor holding a sequence of time points for which to solve for
            `y`, in either increasing or decreasing order. The first element of
            this sequence is taken to be the initial time point.
        rtol: optional float64 Tensor specifying an upper bound on relative error,
            per element of `y`.
        atol: optional float64 Tensor specifying an upper bound on absolute error,
            per element of `y`.
        method: optional string indicating the integration method to use.
        options: optional dict of configuring options for the indicated integration
            method. Can only be provided if a `method` is explicitly set.
        event_fn: Function that maps the state `y` to a Tensor. The solve terminates when
            event_fn evaluates to zero. If this is not None, all but the first elements of
            `t` are ignored.

    Returns:
        y: Tensor, where the first dimension corresponds to different
            time points. Contains the solved value of y for each desired time point in
            `t`, with the initial value `y0` being the first element along the first
            dimension.

    Raises:
        ValueError: if an invalid `method` is provided.
    """

    shapes, func, y0, t, rtol, atol, method, options, event_fn, t_is_reversed = _check_inputs(func, y0, t, rtol, atol, method, options, event_fn, SOLVERS)
    solver = SOLVERS[method](func=func, y0=y0, rtol=rtol, atol=atol, **options)

    if event_fn is None:
        solution = solver.integrate(t)
    else:
        event_t, solution = solver.integrate_until_event(t[0], event_fn)
        event_t = event_t.to(t)
        if t_is_reversed:
            event_t = -event_t

    if shapes is not None:
        solution = _flat_to_shape(solution, (len(t),), shapes)

    if event_fn is None:
        return solution
    else:
        return event_t, solution
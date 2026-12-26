"""Fixed-step integration."""

from collections.abc import Callable

from torch import Tensor


def rk4_step(f: Callable[[Tensor], Tensor], x: Tensor, dt: float) -> Tensor:
    """One classical Runge-Kutta 4 step. Inputs are held constant inside `f`."""
    k1 = f(x)
    k2 = f(x + 0.5 * dt * k1)
    k3 = f(x + 0.5 * dt * k2)
    k4 = f(x + dt * k3)
    return x + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)

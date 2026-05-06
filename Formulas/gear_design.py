import sympy as sp
import numpy as np
from typing import Iterable, Mapping, Sequence, Callable, Any

# --------------------
# Gears
# --------------------
# minimum pinion teeth (if mating gear has more teeth than the pinion) Shigley equation 13-11
def min_pinion_teeth(pressure_angle_deg: float, gear_ratio: float, k: float) -> int:
    phi = np.radians(pressure_angle_deg)
    return int(np.ceil(((2*k) / ((1+2*gear_ratio)*np.sin(phi)**2))*(gear_ratio + np.sqrt(gear_ratio**2 + (1+2*gear_ratio)*np.sin(phi)**2))))

# contact ratio z
def contact_ratio(N_p: int, N_g: int, pressure_angle_deg: float, P_d: float) -> float:
    phi = np.radians(pressure_angle_deg)
    return (1/(2*P_d))*(np.sqrt((N_p + 2)**2 - (N_p*np.cos(phi))**2) + np.sqrt((N_g + 2)**2 - (N_g*np.cos(phi))**2) - (N_p + N_g)*np.sin(phi))

# --------------------
# Shafts
# --------------------
# 7-4
def sig_a_prime(sig_a, tau_a, K_f, M_a, K_fs, T_a):

# 7-5


# --------------------
# NUMERIC BRIDGE
# --------------------
def as_numeric(expr: sp.Expr,
               args: Sequence[sp.Symbol],
               modules: str | Sequence[str] = ("numpy",),
               ) -> Callable[..., Any]:
    """
    Convert a SymPy expression into a numeric function.

    Example:
        f = as_numeric(expr, (d,))
        f(0.02) -> numeric result
    """
    return sp.lambdify(args, expr, modules=modules)

def evalf(expr: sp.Expr,
          values: Mapping[sp.Symbol, Any],
          subs_first: bool = True) -> sp.Expr:
    """
    Substitute numeric values and evaluate to a float-ish SymPy number.

    Example:
        evalf(I_circle(d), {d: 0.02}) -> 7.85e-9
    """
    e = expr.subs(values) if subs_first else expr
    return sp.N(e)
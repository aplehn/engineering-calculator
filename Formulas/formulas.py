import sympy as sp
import numpy as np
from typing import Iterable, Mapping, Sequence, Callable, Any

# --------------------
# CONSTANTS (symbolic)
# --------------------
pi = sp.pi  # convenience alias

# --------------------
# AREAS
# --------------------
# Area of a Circle
def A_circle(d):
    return (pi * d**2) / 4

# ---------------------
# MOMENTS OF INERTIA
# ---------------------
# Second Moment of Area I (circle)
def I_circle(d):
    return (pi * d**4) / 64
# Second Moment of Area I (Rectangle)
def I_rectangle(b, h):
    return (b * h**3) / 12
# Polar Moment of Inertia J (Circle)
def J_circle(d):
    return (pi * d**4) / 32

# ---------------------
# STRESSES
# ---------------------
# Axial Stress
def sigma_axial(F, A):
    return F / A
# Bending Stress
def sigma_bending(M, c, I):
    return (M * c) / I
# Torsional Shear Stress (rho is the distance from the center of the shaft to the point where the stress is being calculated)
def tau_torsion(T, r, J):
    return (T * r) / J
# Plane-stress von Mises equivalent stress.
def von_mises_plane_stress(sig_x, sig_y, tau_xy):
    return sp.sqrt(sig_x**2 - sig_x*sig_y + sig_y**2 + 3*tau_xy**2)
# General 3D von Mises equivalent stress.
def von_mises_general(sig_x, sig_y, sig_z, tau_xy, tau_yz, tau_zx):
    return sp.sqrt(((sig_x - sig_y)**2 + (sig_y - sig_z)**2 + (sig_z - sig_x)**2) / 2 + 3*(tau_xy**2 + tau_yz**2 + tau_zx**2))
# Von Mises equivalent stress from principal stresses.
def von_mises_principal(sig_1, sig_2, sig_3):
    return sp.sqrt(((sig_1 - sig_2)**2 + (sig_2 - sig_3)**2 + (sig_3 - sig_1)**2) / 2)
# Maximum shear stress from principal stresses.
def tau_12(sig_1, sig_2):
    return (sig_1 - sig_2) / 2
# Maximum shear stress from principal stresses.
def tau_23(sig_2, sig_3):
    return (sig_2 - sig_3) / 2
# Maximum shear stress from principal stresses.
def tau_31(sig_3, sig_1):
    return (sig_3 - sig_1) / 2
# Maximum shear stress from principal stresses.
def tau_max(sig_1, sig_2, sig_3):
    return max(abs(tau_12(sig_1, sig_2)), abs(tau_23(sig_2, sig_3)), abs(tau_31(sig_3, sig_1)))

# ---------------------
# FAILURE THEORIES
# ---------------------

# # Failure theory flow chart
# if epsilon_f >= 0.05:
#     if S_yt == S_yc: # about equal, code in later
#         if conservative == True:
#             use Maximum Shear Stress Theory (MSS)
#         else:
#             use Distortion Energy Theory (DE) (Von Mises)
#     else:
#         use Ductile Coulomb Mohr Theory (DCM)
# else:
#     if conservative == True:
#         use Brittle Coulomb Mohr Theory (BCM)
#     else:
#         use Modified Mohr Theory (MM)


# Distortion Energy Theory (Von Mises)
def S_distortion(S_yield, Sig_vm):
    return S_yield / Sig_vm
# Maximum Shear Stress Theory (Tresca)
def S_max_shear(S_yield, tau_max):
    return (S_yield/2) / tau_max

# Modified Mohr Theory (for brittle materials)
def S_mohr_brittle(S_ut, S_uc, sig_1, sig_2, sig_3):
    C_1 = (1/2) * (sp.Abs(sig_1 - sig_2) + ((2 * S_ut - sp.Abs(S_uc)) / -sp.Abs(S_uc)) * (sig_1 + sig_2))
    C_2 = (1/2) * (sp.Abs(sig_2 - sig_3) + ((2 * S_ut - sp.Abs(S_uc)) / -sp.Abs(S_uc)) * (sig_2 + sig_3))
    C_3 = (1/2) * (sp.Abs(sig_3 - sig_1) + ((2 * S_ut - sp.Abs(S_uc)) / -sp.Abs(S_uc)) * (sig_3 + sig_1))
    Sig_eff = max(C_1, C_2, C_3, sig_1, sig_2, sig_3)
    return Sig_eff, (S_ut / Sig_eff)

# MODIFIED MOHR THEORY (for brittle materials)
def S_BCM(S_ut, S_uc, sig1, sig2, sig3):
    # sort principal stresses
    sigs = sorted([sig1, sig2, sig3], reverse=True)
    s1, s2, s3 = sigs

    # Case 1: all tensile
    if s3 >= 0:
        n = S_ut / s1

    # Case 2: all compressive
    elif s1 <= 0:
        n = abs(S_uc / s3)

    # Case 3: mixed tension-compression
    else:
        n = 1 / (s1/S_ut - s3/S_uc)
    return n

# ---------------------
# FATIGUE
# ---------------------
def S_e_prime_steel_MPa(S_ut):
    if S_ut <= 1400:
        return 0.5 * S_ut
    else:
        return 700
    
def S_e_prime_steel_ksi(S_ut):
    if S_ut <= 200:
        return 0.5 * S_ut
    else:
        return 100
    
def k_a_MPa(S_ut, surface_finish):
    if surface_finish == "ground":
        a = 1.38
        b = -0.067
    elif surface_finish == "machined" or surface_finish == "cold-drawn":
        a = 3.04
        b = -0.217
    elif surface_finish == "hot-rolled":
        a = 38.6
        b = -0.65
    elif surface_finish == "as-forged":
        a = 54.9
        b = -0.758
    else:
        raise ValueError("Invalid surface finish type")
    return a * (S_ut)**b

def k_a_ksi(S_ut, surface_finish):
    if surface_finish == "ground":
        a = 1.21
        b = -0.067
    elif surface_finish == "machined" or surface_finish == "cold-drawn":
        a = 2.0
        b = -0.217
    elif surface_finish == "hot-rolled":
        a = 11.0
        b = -0.65
    elif surface_finish == "as-forged":
        a = 12.7
        b = -0.758
    else:
        raise ValueError("Invalid surface finish type")
    return a * (S_ut)**b

# For rotating cross sections, for axial loading K_b = 1
def k_b_in(d):
    if d >= 0.3 and d <= 2:
        return (d/0.3)**(-0.107)
    elif d > 2 and d <= 10:
        return (0.91*d)**(-0.157)
    else:
        raise ValueError("Diameter out of range for k_b calculation")
def k_b_mm(d):
    if d >= 7.62 and d <= 51.0:
        return (d/7.62)**(-0.107)
    elif d > 51.0 and d <= 254:
        return (1.51*d)**(-0.157)
    else:
        raise ValueError("Diameter out of range for k_b calculation")
    
def k_c(Load_type):
    if Load_type == "bending":
        return 1.0
    elif Load_type == "axial":
        return 0.85
    elif Load_type == "torsion":
        return 0.59
    else:
        raise ValueError("Invalid load type for k_c calculation")
    
def k_d_F(T):
    return 0.98 + 3.5e-4*T - 6.5e-7*T**2
def k_d_C(T):
    return 0.99 + 5.9e-4*T - 2.1e-7*T**2

def k_e__z_a(z_a):
    return 1 - 0.08*z_a
import numpy as np

def k_e__rf(rf_percent):
    """
    Returns the Marin reliability factor k_e
    given a reliability factor percentage (0–100).
    """

    # Reliability table (percent, k_e)
    rf_table = np.array([50.0, 90.0, 95.0, 99.0, 99.9, 99.99])
    ke_table = np.array([1.000, 0.897, 0.868, 0.814, 0.753, 0.702])

    if rf_percent < rf_table.min() or rf_percent > rf_table.max():
        raise ValueError(
            f"Reliability factor must be between {rf_table.min()}% and {rf_table.max()}%"
        )

    return np.interp(rf_percent, rf_table, ke_table)

# def Se(S_ut, k_a, k_b, k_c, k_d=1, k_e=1, k_f=1):
#     return Se_prime_steel(S_ut) * k_a * k_b * k_c * k_d * k_e * k_f

def f_MPa(S_ut):
    if S_ut > 500 and S_ut < 1400:
        return 1.06 - 4.1e-4*S_ut + 1.5e-7*S_ut**2
    else:
        raise ValueError("S_ut out of range for f_MPa calculation")
def f_ksi(S_ut):
    if S_ut > 70 and S_ut < 200:
        return 1.06 - 2.8e-3*S_ut + 6.9e-6*S_ut**2
    else:
        raise ValueError("S_ut out of range for f_ksi calculation")
    
def S_f(S_ut, S_e, f, N):
    if N <= 1e3:
        a = (S_ut)**2 / f*S_ut
        b = -(1/3)*np.log10((S_ut) / (f*S_ut))
        return a * N**b
    elif N <= 1e6:
        a = (f*S_ut)**2 / S_e
        b = -(1/3)*np.log10((f*S_ut) / S_e)
        return a * N**b
    else:
        return S_e
    
def N(S_ut, S_e, f, S_f):
    if S_f < S_e:
        return "Infinite life (S_f < S_e)"
    elif S_f < f*S_ut:
        a = (f*S_ut)**2 / S_e
        b = -(1/3)*np.log10((f*S_ut) / S_e)
        return (S_f / a)**(1/b)
    elif S_f < S_ut:
        # a = (S_ut)**2 / f*S_ut
        # b = -(1/3)*np.log10((S_ut) / (f*S_ut))
        # return (S_f / a)**(1/b)
        return 0
    else:
        return 0
    

# ---------------------
# BUCKLING
# ---------------------



# ---------------------
# MOHR'S CIRCLE
# ---------------------
def mohr_circle_center(sig_x, sig_y):
    return (sig_x + sig_y) / 2
def mohr_circle_radius(sig_x, sig_y, tau_xy):
    return sp.sqrt(((sig_x - sig_y) / 2)**2 + tau_xy**2)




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
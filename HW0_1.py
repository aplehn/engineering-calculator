import numpy as np
import sympy as sp
from sympy.physics.vector import dynamicsymbols
from sympy.physics.vector.printing import vpprint, vlatex
from IPython.display import Math, display

import Formulas.formulas as f

sig_xx = 400 # MPa
sig_yy = 600 # MPa
tau_xy = -75 # MPa

sig_1 = f.mohr_circle_center(sig_xx, sig_yy) + f.mohr_circle_radius(sig_xx, sig_yy, tau_xy)
sig_3 = f.mohr_circle_center(sig_xx, sig_yy) - f.mohr_circle_radius(sig_xx, sig_yy, tau_xy)
sig_2 = f.mohr_circle_center(sig_xx, sig_yy)
tau_max = f.mohr_circle_radius(sig_xx, sig_yy, tau_xy)

print("Principal Stresses (MPa):")
print(f"Sigma 1: {sig_1}")
print(f"Sigma 2: {sig_2}")
print(f"Sigma 3: {sig_3}")
print(f"Maximum Shear Stress (MPa): {tau_max}")
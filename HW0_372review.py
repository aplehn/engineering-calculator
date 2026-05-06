import numpy as np
import sympy as sp
from sympy.physics.vector import dynamicsymbols
from sympy.physics.vector.printing import vpprint, vlatex
from IPython.display import Math, display

import Formulas.formulas as f

F_x, F_z, d, l, a = sp.symbols('F_x, F_z, d, l, a')

sigma_x = F_x / f.A_circle(d)
sigma_bz = f.sigma_bending(F_z*l, d/2, f.I_circle(d))

sigma_xx = sigma_x + sigma_bz

tau_xy = f.tau_torsion(F_z*a, d/2, f.J_circle(d))

display("Normal Stress (sigma_xx):")
display(Math(vlatex(sigma_xx)))
display(sp.simplify(sigma_xx))

display("Shear Stress (tau_xy):")
display(Math(vlatex(tau_xy)))
display(sp.simplify(tau_xy))
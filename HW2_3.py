import numpy as np
import sympy as sp
from sympy.physics.vector import dynamicsymbols
from sympy.physics.vector.printing import vpprint, vlatex
from IPython.display import Math, display

import Formulas.gear_design as gd

# N_p = gd.min_pinion_teeth(20, 4, 1.0)
# print(f"Minimum pinion teeth: {N_p}")

z_23 = gd.contact_ratio(16, 64, 20, 4.05)
print(f"Contact ratio z_23: {z_23}")

z_45 = gd.contact_ratio(20, 60, 20, 4.05)
print(f"Contact ratio z_45: {z_45}")
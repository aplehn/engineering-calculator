import numpy as np
import sympy as sp
from sympy.physics.vector import dynamicsymbols
from sympy.physics.vector.printing import vpprint, vlatex
from IPython.display import Math, display

import Formulas.formulas as f

print("Number of cycles:")
print(f.N(1399.9, 400.0, f.f_MPa(1399.9), 500.0))
print(f.f_MPa(1399.9))
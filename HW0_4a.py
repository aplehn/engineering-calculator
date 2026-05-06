import numpy as np
import sympy as sp
from sympy.physics.vector import dynamicsymbols
from sympy.physics.vector.printing import vpprint, vlatex
from IPython.display import Math, display

import Formulas.formulas as f

print("S_e' for Steel at 1600 MPa:")
print(f.S_e_prime_steel_MPa(1600))

print("k_a")
print(f.k_a_MPa(1600, "machined"))

print("k_b")
print(f.k_b_mm(50))

print("k_c")
print(f.k_c("bending"))

print("k_d")
print(f.k_d_C(300))

print("k_e")
print(f.k_e__rf(50.0))

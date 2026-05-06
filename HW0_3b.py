import numpy as np
import sympy as sp
from sympy.physics.vector import dynamicsymbols
from sympy.physics.vector.printing import vpprint, vlatex
from IPython.display import Math, display

import Formulas.formulas as f

F_x, F_z, d, l, a = sp.symbols('F_x, F_z, d, l, a')

sig_1 = 1000 # MPa
sig_2 = 0 # MPa
sig_3 = -200 # MPa

Sigma_vm = f.von_mises_principal(sig_1, sig_2, sig_3)
tau_max = f.tau_max(sig_1, sig_2, sig_3)

Mod_mohr = f.S_mohr_brittle(420, 1300, sig_1, sig_2, sig_3)

display("Von Mises Equivalent Stress (Sigma_vm):")
display(Math(vlatex(Sigma_vm)))
display(Sigma_vm)

display("Maximum Shear Stress (tau_max):")
display(Math(vlatex(tau_max)))
display(tau_max)

display((sig_1-sig_3)/2)

display("Modified Mohr Theory (Safety Factor):")
display(Math(vlatex(Mod_mohr)))
display(Mod_mohr)
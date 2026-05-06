import numpy as np
import sympy as sp
from sympy.physics.vector import dynamicsymbols
from sympy.physics.vector.printing import vpprint, vlatex
from IPython.display import Math, display

import numpy as np
import Formulas.Shear_Moment_Diagrams as smd
from Formulas.formulas import sigma_bending, tau_torsion #E, G, Ixx, Iyy, J, c, A


if __name__ == "__main__":
    L = 8.784
    support_x = [0.827, 9.601 - 0.827]

    point_forces = [
        {"x": 3.397, "Fy": 4161.5, "Fz": 11433.6},
        {"x": 6.587, "Fy": 7357.5, "Fz": 0.0},
    ]

    point_moments = [
        #{"x": 4.0, "Mz": 120.0, "My": 0.0},
        #{"x": 8.0, "Mz": 0.0, "My": -60.0},
    ]

    results = smd.beam_internal_loads_2plane(
        L=L,
        support_x=support_x,
        point_forces=point_forces,
        point_moments=point_moments,
        dx=0.01,
        make_plots=True
    )

    # torques = [
    #     {"x": 3.19, "T": 3845.0},   # gear input torque, lbf-in
    #     {"x": 6.272, "T": -3991.0}, # drum output torque, lbf-in
    #     {"x": 8.0, "T": 146.0},     # small balancing correction if needed
    # ]

    # results = td.torque_diagram(L, torques, dx=0.001, plot=True)

    # print("Internal torque values computed.")
    # print("Max |T| =", np.max(np.abs(results["T_internal"])))

    # sigma_bending_max = max(
    #     max(abs(sigma_bending(results["max_moments"]["Mz"], 0.256, 0.0001)), abs(sigma_bending(results["max_moments"]["My"], 0.256, 0.0001))),
    #     abs(sigma_bending(results["max_moments"]["M_res"], 0.256, 0.0001))


    print("Reaction forces:")
    for k, v in results["reactions"].items():
        print(f"{k} = {v:.4f}" if isinstance(v, (int, float, np.floating)) else f"{k} = {v}")

    print("\nMaximum bending moments:")
    print(f"Max Mz = {results['max_moments']['Mz']:.2f} lbf-in")
    print(f"Max My = {results['max_moments']['My']:.2f} lbf-in")
    print(f"Max M_res = {results['max_moments']['M_res']:.2f} lbf-in")

    
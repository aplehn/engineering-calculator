import numpy as np
import Formulas.Torque_Diagram as td

if __name__ == "__main__":
    L = 8.784

    torques = [
        {"x": 3.19, "T": 3845.0},   # gear input torque, lbf-in
        {"x": 6.272, "T": -3991.0}, # drum output torque, lbf-in
        {"x": 8.0, "T": 146.0},     # small balancing correction if needed
    ]

    results = td.torque_diagram(L, torques, dx=0.001, plot=True)

    print("Internal torque values computed.")
    print("Max |T| =", np.max(np.abs(results["T_internal"])))
import numpy as np
import Formulas.Shear_Moment_Diagrams as smd

if __name__ == "__main__":
    L = 10.0
    support_x = [0.827, 9.601-0.827]

    point_forces = [
        {"x": 3.397, "Fy": 4161.5, "Fz": 11433.6},
        {"x": 6.0, "Fy": 0.0, "Fz": 75.0},
        {"x": 7.5, "Fy": -50.0, "Fz": 20.0},
    ]

    point_moments = [
        {"x": 4.0, "Mz": 120.0, "My": 0.0},
        {"x": 8.0, "Mz": 0.0, "My": -60.0},
    ]

    results = smd.beam_internal_loads_2plane(
        L=L,
        support_x=support_x,
        point_forces=point_forces,
        point_moments=point_moments,
        dx=0.01,
        make_plots=True
    )

    print("Reaction forces:")
    for k, v in results["reactions"].items():
        print(f"{k} = {v:.4f}" if isinstance(v, (int, float, np.floating)) else f"{k} = {v}")
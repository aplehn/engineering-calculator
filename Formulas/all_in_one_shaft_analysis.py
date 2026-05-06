import numpy as np
import matplotlib.pyplot as plt


def build_piecewise_profile(x, starts, values, L, default=None):
    starts = np.asarray(starts, dtype=float)
    values = np.asarray(values, dtype=float)
    if len(starts) != len(values):
        raise ValueError("starts and values must have the same length.")
    if default is None:
        default = values[0]
    profile = np.full_like(x, default, dtype=float)
    starts_ext = np.append(starts, L)
    for i in range(len(values)):
        if i < len(values) - 1:
            mask = (x >= starts_ext[i]) & (x < starts_ext[i + 1])
        else:
            mask = (x >= starts_ext[i]) & (x <= starts_ext[i + 1])
        profile[mask] = values[i]
    return profile


def shaft_beam_solver_2plane(
    L,
    support_x,
    point_forces=None,
    point_moments=None,
    point_torques=None,
    diameters=None,
    diameter_starts=None,
    E=30e6,
    Kt_bending=None,
    Kts_torsion=None,
    Kt_starts=None,
    dx=0.001,
):
    if point_forces is None:
        point_forces = []
    if point_moments is None:
        point_moments = []
    if point_torques is None:
        point_torques = []

    if L <= 0:
        raise ValueError("L must be positive.")
    support_x = np.asarray(support_x, dtype=float)
    if len(support_x) != 2:
        raise ValueError("support_x must contain exactly two support locations.")

    xA, xB = np.sort(support_x)
    span = xB - xA
    if span <= 0:
        raise ValueError("Support locations must be distinct and ordered.")
    if xA < 0 or xB > L:
        raise ValueError("Support locations must lie within [0, L].")

    force_x = np.array([f["x"] for f in point_forces], dtype=float) if point_forces else np.array([])
    Fy = np.array([f.get("Fy", 0.0) for f in point_forces], dtype=float) if point_forces else np.array([])
    Fz = np.array([f.get("Fz", 0.0) for f in point_forces], dtype=float) if point_forces else np.array([])

    moment_x = np.array([m["x"] for m in point_moments], dtype=float) if point_moments else np.array([])
    My_applied = np.array([m.get("My", 0.0) for m in point_moments], dtype=float) if point_moments else np.array([])
    Mz_applied = np.array([m.get("Mz", 0.0) for m in point_moments], dtype=float) if point_moments else np.array([])

    torque_x = np.array([t["x"] for t in point_torques], dtype=float) if point_torques else np.array([])
    T_applied = np.array([t.get("T", 0.0) for t in point_torques], dtype=float) if point_torques else np.array([])

    for arr, name in [
        (force_x, "point force"),
        (moment_x, "point moment"),
        (torque_x, "point torque"),
    ]:
        if np.any(arr < 0) or np.any(arr > L):
            raise ValueError(f"All {name} locations must lie within [0, L].")

    # Reactions
    By = -(np.sum(Fy * (force_x - xA)) + np.sum(Mz_applied)) / span
    Ay = -(np.sum(Fy) + By)

    Bz = -(np.sum(Fz * (force_x - xA)) + np.sum(My_applied)) / span
    Az = -(np.sum(Fz) + Bz)

    # Grid
    extra_points = [0.0, L, xA, xB]
    if force_x.size:
        extra_points.extend(force_x.tolist())
    if moment_x.size:
        extra_points.extend(moment_x.tolist())
    if torque_x.size:
        extra_points.extend(torque_x.tolist())
    if diameter_starts is not None:
        extra_points.extend(np.asarray(diameter_starts, dtype=float).tolist())
    if Kt_starts is not None:
        extra_points.extend(np.asarray(Kt_starts, dtype=float).tolist())

    x_base = np.arange(0.0, L + dx, dx)
    x = np.unique(np.sort(np.concatenate([x_base, np.array(extra_points, dtype=float)])))

    # Shear
    Vy = np.where(x >= xA, Ay, 0.0) + np.where(x >= xB, By, 0.0)
    Vz = np.where(x >= xA, Az, 0.0) + np.where(x >= xB, Bz, 0.0)

    for xi, fyi, fzi in zip(force_x, Fy, Fz):
        Vy += np.where(x >= xi, fyi, 0.0)
        Vz += np.where(x >= xi, fzi, 0.0)

    # Bending moments
    Mz = np.where(x >= xA, Ay * (x - xA), 0.0) + np.where(x >= xB, By * (x - xB), 0.0)
    My = np.where(x >= xA, Az * (x - xA), 0.0) + np.where(x >= xB, Bz * (x - xB), 0.0)

    for xi, fyi, fzi in zip(force_x, Fy, Fz):
        Mz += np.where(x >= xi, fyi * (x - xi), 0.0)
        My += np.where(x >= xi, fzi * (x - xi), 0.0)

    for xi, mzi in zip(moment_x, Mz_applied):
        Mz += np.where(x >= xi, mzi, 0.0)
    for xi, myi in zip(moment_x, My_applied):
        My += np.where(x >= xi, myi, 0.0)

    Mres = np.sqrt(My**2 + Mz**2)
    theta = np.arctan2(Mz, My)
    cutoff = max(1e-9, 1e-6 * np.max(Mres) if np.max(Mres) > 0 else 1e-9)
    theta = np.where(Mres > cutoff, theta, np.nan)

    # Torque diagram
    T = np.zeros_like(x)
    for xi, Ti in zip(torque_x, T_applied):
        T += np.where(x >= xi, Ti, 0.0)

    if diameters is None or diameter_starts is None:
        raise ValueError("diameters and diameter_starts are required to compute stress.")
    d = build_piecewise_profile(x, diameter_starts, diameters, L)

    if Kt_bending is None or Kts_torsion is None or Kt_starts is None:
        Kt = np.ones_like(x)
        Kts = np.ones_like(x)
    else:
        Kt = build_piecewise_profile(x, Kt_starts, Kt_bending, L)
        Kts = build_piecewise_profile(x, Kt_starts, Kts_torsion, L)

    I = (np.pi / 64.0) * d**4
    J = (np.pi / 32.0) * d**4

    sigma_b_nom = (Mres * (d / 2.0)) / I
    tau_t_nom = (T * (d / 2.0)) / J
    sigma_vm_nom = np.sqrt(sigma_b_nom**2 + 3.0 * tau_t_nom**2)

    sigma_b_adj = Kt * sigma_b_nom
    tau_t_adj = Kts * tau_t_nom
    sigma_vm_adj = np.sqrt(sigma_b_adj**2 + 3.0 * tau_t_adj**2)

    return {
        "x": x,
        "reactions": {"Ay": Ay, "By": By, "Az": Az, "Bz": Bz, "xA": xA, "xB": xB},
        "Vy": Vy,
        "Vz": Vz,
        "Mz": Mz,
        "My": My,
        "Mres": Mres,
        "theta": theta,
        "T": T,
        "d": d,
        "Kt": Kt,
        "Kts": Kts,
        "sigma_b_nom": sigma_b_nom,
        "tau_t_nom": tau_t_nom,
        "sigma_vm_nom": sigma_vm_nom,
        "sigma_b_adj": sigma_b_adj,
        "tau_t_adj": tau_t_adj,
        "sigma_vm_adj": sigma_vm_adj,
        "equilibrium_checks": {
            "sum_Fy": Ay + By + np.sum(Fy),
            "sum_Fz": Az + Bz + np.sum(Fz),
            "sum_T": np.sum(T_applied),
        },
        "maxima": {
            "max_abs_Vy": np.max(np.abs(Vy)),
            "max_abs_Vz": np.max(np.abs(Vz)),
            "max_abs_Mz": np.max(np.abs(Mz)),
            "max_abs_My": np.max(np.abs(My)),
            "max_abs_Mres": np.max(np.abs(Mres)),
            "max_abs_T": np.max(np.abs(T)),
            "max_sigma_vm_nom": np.max(sigma_vm_nom),
            "max_sigma_vm_adj": np.max(sigma_vm_adj),
            "x_max_sigma_vm_nom": x[np.argmax(sigma_vm_nom)],
            "x_max_sigma_vm_adj": x[np.argmax(sigma_vm_adj)],
        },
    }


def plot_shaft_results(results, title_prefix="Shaft Analysis", save_prefix=None):
    x = results["x"]

    fig, axs = plt.subplots(4, 2, figsize=(13, 14))
    axs = axs.ravel()

    plots = [
        (results["d"], "Diameter (in)", f"{title_prefix} - Shaft Geometry"),
        (results["Vy"], "Vy (lbf)", f"{title_prefix} - Shear in x-y Plane"),
        (results["Vz"], "Vz (lbf)", f"{title_prefix} - Shear in x-z Plane"),
        (results["Mz"], "Mz (lbf-in)", f"{title_prefix} - Bending in x-y Plane"),
        (results["My"], "My (lbf-in)", f"{title_prefix} - Bending in x-z Plane"),
        (results["Mres"], "Mres (lbf-in)", f"{title_prefix} - Resultant Bending"),
        (results["T"], "T (lbf-in)", f"{title_prefix} - Torque Diagram"),
        (results["sigma_vm_adj"] / 1000.0, "Adjusted von Mises Stress (ksi)", f"{title_prefix} - Estimated Max Stress"),
    ]

    for ax, (y, ylabel, title) in zip(axs, plots):
        ax.plot(x, y)
        ax.axhline(0.0, linewidth=1)
        ax.set_xlabel("x (in)")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(True)

    plt.tight_layout()
    if save_prefix:
        fig.savefig(f"{save_prefix}_overview.png", dpi=200)
    plt.show()

    fig2 = plt.figure(figsize=(10, 4))
    plt.plot(x, results["theta"])
    plt.xlabel("x (in)")
    plt.ylabel("theta (rad)")
    plt.title(f"{title_prefix} - Bending Direction Angle")
    plt.grid(True)
    plt.tight_layout()
    if save_prefix:
        fig2.savefig(f"{save_prefix}_angle.png", dpi=200)
    plt.show()


if __name__ == "__main__":
    L = 8.784
    support_x = [0.256, 8.528]

    #diameters = [0.591, 0.85, 0.709, 0.591]
    diameters = [0.787, 0.787 * 1.2 * 1.2, 0.787 * 1.2, 0.787]
    diameter_starts = [0.0, 0.512, 0.972, 4.522]

    # Example concentration factors. Replace with your actual regions and values.
    Kt_starts = [0.0, 0.512, 0.972, 4.522]
    Kt_bending = [1.0, 1.0, 1.0, 1.0]
    Kts_torsion = [1.0, 1.0, 1.0, 1.0]

    N_TO_LBF = 0.22480894387096

    drum_force = 4509.0 * N_TO_LBF
    gear_tangential_force = 11433.6 * N_TO_LBF

    point_forces = [
        {"x": 3.19, "Fy": gear_tangential_force, "Fz": 0.0, "label": "Gear Ft"},
        {"x": 6.272, "Fy": drum_force, "Fz": 0.0, "label": "Drum Load"},
    ]

    point_moments = []

    gear_pitch_diameter = 2.992
    drum_diameter = 7.874

    T_gear = gear_tangential_force * (gear_pitch_diameter / 2.0)
    T_drum = -drum_force * (drum_diameter / 2.0)

    point_torques = [
        {"x": 3.19, "T": T_gear, "label": "Gear Torque"},
        {"x": 6.272, "T": T_drum, "label": "Drum Torque"},
    ]

    results = shaft_beam_solver_2plane(
        L=L,
        support_x=support_x,
        point_forces=point_forces,
        point_moments=point_moments,
        point_torques=point_torques,
        diameters=diameters,
        diameter_starts=diameter_starts,
        E=30e6,
        Kt_bending=Kt_bending,
        Kts_torsion=Kts_torsion,
        Kt_starts=Kt_starts,
        dx=0.001,
    )

    print("Reaction forces:")
    for k, v in results["reactions"].items():
        print(f"  {k}: {v:.3f}")

    print("\nEquilibrium checks:")
    for k, v in results["equilibrium_checks"].items():
        print(f"  {k}: {v:.6f}")

    print("\nMax values:")
    for k, v in results["maxima"].items():
        if "sigma" in k:
            print(f"  {k}: {v/1000.0:.3f} ksi")
        else:
            print(f"  {k}: {v:.3f}")

    plot_shaft_results(results, title_prefix="Drum Shaft Example", save_prefix="drum_shaft_example")

import numpy as np
import matplotlib.pyplot as plt


def beam_internal_loads_2plane(
    L,
    support_x,
    point_forces=None,
    point_moments=None,
    dx=0.001,
    make_plots=True
):
    """
    Compute reactions, shear diagrams, and bending moment diagrams
    for a beam/shaft along the x-axis with loading in both x-y and x-z planes.

    Parameters
    ----------
    L : float
        Total beam length.

    support_x : array-like of length 2
        x-locations of the two supports, e.g. [xA, xB].

    point_forces : list of dict, optional
        Each dict defines a point force:
        {
            "x": float,   # location along beam
            "Fy": float,  # force in y-direction
            "Fz": float   # force in z-direction
        }
        Missing Fy or Fz are treated as zero.

    point_moments : list of dict, optional
        Each dict defines a point moment:
        {
            "x": float,   # location along beam
            "My": float,  # applied bending moment about y-axis
            "Mz": float   # applied bending moment about z-axis
        }
        Missing My or Mz are treated as zero.

        Convention:
        - My contributes directly to the x-z plane bending moment diagram
        - Mz contributes directly to the x-y plane bending moment diagram

    dx : float, optional
        Step size for x-grid.

    make_plots : bool, optional
        If True, generate shear and bending moment plots.

    Returns
    -------
    results : dict
        Dictionary containing:
        - "x"
        - "reactions"
        - "Vy", "Vz"
        - "Mz", "My"

        Notes:
        Vy and Mz correspond to loading in the x-y plane.
        Vz and My correspond to loading in the x-z plane.

    Sign convention
    ---------------
    - Positive Fy increases Vy
    - Positive Fz increases Vz
    - dMz/dx = Vy
    - dMy/dx = Vz

    Reaction calculation
    --------------------
    Done separately in each plane using static equilibrium:
    sum F = 0
    sum M about left support = 0
    """

    if point_forces is None:
        point_forces = []
    if point_moments is None:
        point_moments = []

    support_x = np.asarray(support_x, dtype=float)
    if len(support_x) != 2:
        raise ValueError("support_x must contain exactly two support locations.")

    xA, xB = np.sort(support_x)
    if not (0 <= xA <= L and 0 <= xB <= L):
        raise ValueError("Support locations must lie within the beam length.")

    # Extract force data
    force_x = np.array([f["x"] for f in point_forces], dtype=float) if point_forces else np.array([])
    Fy = np.array([f.get("Fy", 0.0) for f in point_forces], dtype=float) if point_forces else np.array([])
    Fz = np.array([f.get("Fz", 0.0) for f in point_forces], dtype=float) if point_forces else np.array([])

    # Extract moment data
    moment_x = np.array([m["x"] for m in point_moments], dtype=float) if point_moments else np.array([])
    My_applied = np.array([m.get("My", 0.0) for m in point_moments], dtype=float) if point_moments else np.array([])
    Mz_applied = np.array([m.get("Mz", 0.0) for m in point_moments], dtype=float) if point_moments else np.array([])

    # Basic location checks
    for arr, name in [(force_x, "point force"), (moment_x, "point moment")]:
        if np.any(arr < 0) or np.any(arr > L):
            raise ValueError(f"All {name} locations must lie within [0, L].")

    span = xB - xA
    if abs(span) < 1e-12:
        raise ValueError("Support locations must be distinct.")

    # ---------------------------------------------------------
    # Solve reactions in y-plane: Ay, By
    # Equilibrium:
    # Ay + By + sum(Fy) = 0
    # By*(xB-xA) + sum(Fy*(x_i-xA)) + sum(Mz) = 0
    #
    # Note: Mz contributes to x-y plane bending moment equilibrium.
    # ---------------------------------------------------------
    By = -(np.sum(Fy * (force_x - xA)) + np.sum(Mz_applied)) / span
    Ay = -(np.sum(Fy) + By)

    # ---------------------------------------------------------
    # Solve reactions in z-plane: Az, Bz
    # Az + Bz + sum(Fz) = 0
    # Bz*(xB-xA) + sum(Fz*(x_i-xA)) + sum(My) = 0
    #
    # Note: My contributes to x-z plane bending moment equilibrium.
    # ---------------------------------------------------------
    Bz = -(np.sum(Fz * (force_x - xA)) + np.sum(My_applied)) / span
    Az = -(np.sum(Fz) + Bz)

    # Build x-grid and include all discontinuity points
    x_base = np.arange(0.0, L + dx, dx)
    x = np.concatenate([
        x_base,
        [xA, xB, L],
        force_x if force_x.size else np.array([]),
        moment_x if moment_x.size else np.array([])
    ])
    x = np.unique(np.sort(x))

    # ---------------------------------------------------------
    # Shear force diagrams
    # Vy for x-y plane
    # Vz for x-z plane
    # ---------------------------------------------------------
    Vy = np.where(x >= xA, Ay, 0.0) + np.where(x >= xB, By, 0.0)
    Vz = np.where(x >= xA, Az, 0.0) + np.where(x >= xB, Bz, 0.0)

    for xi, fyi, fzi in zip(force_x, Fy, Fz):
        Vy += np.where(x >= xi, fyi, 0.0)
        Vz += np.where(x >= xi, fzi, 0.0)

    # ---------------------------------------------------------
    # Bending moment diagrams
    # Mz for x-y plane, from Vy and applied Mz
    # My for x-z plane, from Vz and applied My
    # ---------------------------------------------------------
    Mz = np.where(x >= xA, Ay * (x - xA), 0.0) + np.where(x >= xB, By * (x - xB), 0.0)
    My = np.where(x >= xA, Az * (x - xA), 0.0) + np.where(x >= xB, Bz * (x - xB), 0.0)

    for xi, fyi, fzi in zip(force_x, Fy, Fz):
        Mz += np.where(x >= xi, fyi * (x - xi), 0.0)
        My += np.where(x >= xi, fzi * (x - xi), 0.0)

    # Applied point moments create jumps in moment diagrams
    for xi, mzi in zip(moment_x, Mz_applied):
        Mz += np.where(x >= xi, mzi, 0.0)

    for xi, myi in zip(moment_x, My_applied):
        My += np.where(x >= xi, myi, 0.0)

    # Resultant bending moment
    M_res = np.sqrt(My**2 + Mz**2)
    # Bending direction angle
    theta = np.arctan2(Mz, My)

    results = {
        "x": x,
        "reactions": {
            "Ay": Ay,
            "By": By,
            "Az": Az,
            "Bz": Bz,
            "xA": xA,
            "xB": xB,
        },
        "Vy": Vy,   # shear in x-y plane
        "Vz": Vz,   # shear in x-z plane
        "Mz": Mz,   # bending moment in x-y plane
        "My": My,   # bending moment in x-z plane
        "M_res": M_res,  # resultant bending moment
        "theta": theta,  # bending direction angle
    }

    # print M_res at supports and at point loads/moments for quick checks
    print("Resultant bending moment at supports and load/moment points:")
    for xi in np.concatenate([support_x, force_x, moment_x]):
        idx = np.searchsorted(x, xi)
        if idx < len(x) and np.isclose(x[idx], xi):
            print(f"x = {xi:.3f}: M_res = {M_res[idx]:.2f} lbf-in")

    if make_plots:
        # Shear x-y
        plt.figure(figsize=(10, 4))
        plt.plot(x, Vy)
        plt.axhline(0, linewidth=1)
        plt.xlabel("x")
        plt.ylabel("Vy")
        plt.title("Internal Shear Force Diagram in x-y Plane")
        plt.grid(True)
        plt.tight_layout()

        # Moment x-y
        plt.figure(figsize=(10, 4))
        plt.plot(x, Mz)
        plt.axhline(0, linewidth=1)
        plt.xlabel("x")
        plt.ylabel("Mz")
        plt.title("Bending Moment Diagram in x-y Plane")
        plt.grid(True)
        plt.tight_layout()

        # Shear x-z
        plt.figure(figsize=(10, 4))
        plt.plot(x, Vz)
        plt.axhline(0, linewidth=1)
        plt.xlabel("x")
        plt.ylabel("Vz")
        plt.title("Internal Shear Force Diagram in x-z Plane")
        plt.grid(True)
        plt.tight_layout()

        # Moment x-z
        plt.figure(figsize=(10, 4))
        plt.plot(x, My)
        plt.axhline(0, linewidth=1)
        plt.xlabel("x")
        plt.ylabel("My")
        plt.title("Bending Moment Diagram in x-z Plane")
        plt.grid(True)
        plt.tight_layout()

        # Resultant bending moment
        plt.figure()
        plt.plot(x, M_res)
        plt.title("Resultant Bending Moment")
        plt.xlabel("x")
        plt.ylabel("M_res")
        plt.grid()

        # Bending direction angle
        plt.figure()
        plt.plot(x, theta)
        plt.title("Bending Direction Angle (rad)")
        plt.xlabel("x")
        plt.ylabel("theta")
        plt.grid()

        plt.show()

    return results
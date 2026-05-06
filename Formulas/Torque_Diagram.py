import numpy as np
import matplotlib.pyplot as plt


def torque_diagram(L, torques, dx=0.001, plot=True):
    """
    Create an internal torque diagram T(x) for a shaft.

    Parameters
    ----------
    L : float
        Total shaft length.

    torques : list of dict
        Each dict should look like:
        {
            "x": float,   # location along shaft
            "T": float    # applied torque at that location
        }

        Sign convention is up to you, but it must be consistent.
        For example:
        - positive T = CCW when looking from the left
        - negative T = CW when looking from the left

    dx : float, optional
        Base spacing for the x-grid.

    plot : bool, optional
        If True, plot the torque diagram.

    Returns
    -------
    results : dict
        {
            "x": x-array,
            "T_internal": internal torque array
        }
    """

    if L <= 0:
        raise ValueError("L must be positive.")

    if torques is None:
        torques = []

    torque_x = np.array([item["x"] for item in torques], dtype=float) if torques else np.array([])
    torque_val = np.array([item["T"] for item in torques], dtype=float) if torques else np.array([])

    if np.any(torque_x < 0) or np.any(torque_x > L):
        raise ValueError("All torque locations must lie within [0, L].")

    # Build x-grid and include all discontinuity points
    x_base = np.arange(0.0, L + dx, dx)
    x = np.concatenate([x_base, [0.0, L], torque_x])
    x = np.unique(np.sort(x))

    # Build torque diagram
    T_internal = np.zeros_like(x)

    for xi, Ti in zip(torque_x, torque_val):
        T_internal += np.where(x >= xi, Ti, 0.0)

    if plot:
        plt.figure(figsize=(10, 4))
        plt.plot(x, T_internal)
        plt.axhline(0, linewidth=1)
        for xi in torque_x:
            plt.axvline(xi, linestyle=":", linewidth=1)
        plt.xlabel("x")
        plt.ylabel("Internal Torque, T")
        plt.title("Torque Diagram")
        plt.grid(True)
        plt.tight_layout()
        plt.show()

    return {
        "x": x,
        "T_internal": T_internal
    }
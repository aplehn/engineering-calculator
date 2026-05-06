
import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import cumulative_trapezoid

def shaft_deflection_english(F, Floc, d, dloc, Rloc, L):
    """
    Finds deflection y and slope dydx for a steel stepped shaft with point loads.
    Units: lb and in.

    Parameters
    ----------
    F : array-like
        Applied point loads in lbf. Upward positive, downward negative.
    Floc : array-like
        Locations of applied point loads in inches from the left end.
    d : array-like
        Shaft diameters in inches for each constant-diameter segment.
    dloc : array-like
        Start location of each diameter segment in inches from the left end.
        Must be same length as d. The final segment is assumed to continue to L.
    Rloc : array-like, length 2
        Bearing/support locations in inches from the left end.
    L : float
        Total shaft length in inches.

    Returns
    -------
    x : ndarray
        Position along shaft, in.
    y : ndarray
        Deflection, in.
    dydx : ndarray
        Slope, rad approximately.
    M : ndarray
        Bending moment, lbf-in.
    MdEI : ndarray
        Curvature term M/EI, 1/in.
    R : ndarray
        Reaction forces at the two supports, lbf.
    diam : ndarray
        Diameter profile along shaft, in.
    EI : ndarray
        Flexural rigidity along shaft, lbf-in^2.
    """
    F = np.array(F, dtype=float)
    Floc = np.array(Floc, dtype=float)
    d = np.array(d, dtype=float)
    dloc = np.array(dloc, dtype=float)
    Rloc = np.array(Rloc, dtype=float)

    dx = 0.0001 * L
    E = 30e6  # psi, approximate for steel

    # 1) Reactions from statics
    R = np.zeros(2)
    R[1] = -np.sum(F * (Floc - Rloc[0])) / (Rloc[1] - Rloc[0])
    R[0] = -(np.sum(F) + R[1])

    # 2) X grid, preserving discontinuity points
    x_base = np.arange(0, L + dx, dx)
    x = np.concatenate([x_base, Floc, dloc, Rloc, [L], dloc[1:]])
    x = np.sort(np.unique(x))

    # 3) Diameter profile
    diam = np.zeros_like(x)
    dloc_ext = np.append(dloc, L)
    for i in range(len(dloc_ext) - 1):
        if i < len(dloc_ext) - 2:
            mask = (x >= dloc_ext[i]) & (x < dloc_ext[i + 1])
        else:
            mask = (x >= dloc_ext[i]) & (x <= dloc_ext[i + 1])
        diam[mask] = d[i]

    # 4) Bending moment
    M = np.zeros_like(x)
    for i in range(2):
        M += np.where(x >= Rloc[i], R[i] * (x - Rloc[i]), 0.0)
    for i in range(len(F)):
        M += np.where(x >= Floc[i], F[i] * (x - Floc[i]), 0.0)

    # 5) EI and M/EI
    I = (np.pi / 64.0) * diam**4
    EI = E * I
    MdEI = M / EI

    # 6) Raw integrations
    dydx_raw = cumulative_trapezoid(MdEI, x, initial=0.0)
    y_raw = cumulative_trapezoid(dydx_raw, x, initial=0.0)

    # 7) Apply y=0 at both supports
    idx1 = np.searchsorted(x, Rloc[0])
    idx2 = np.searchsorted(x, Rloc[1])
    A = np.array([[x[idx1], 1.0],
                  [x[idx2], 1.0]])
    b = np.array([-y_raw[idx1], -y_raw[idx2]])
    C0, C1 = np.linalg.solve(A, b)

    dydx = dydx_raw + C0
    y = y_raw + C0 * x + C1

    return x, y, dydx, M, MdEI, R, diam, EI


def plot_results(x, y, M, diam, Rloc, Floc, F, title, prefix):
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.plot(x, diam)
    for r in Rloc:
        ax.axvline(r, linestyle="--", linewidth=1)
    for loc in Floc:
        ax.axvline(loc, linestyle=":", linewidth=1)
    ax.set_xlabel("x (in)")
    ax.set_ylabel("Diameter (in)")
    ax.set_title(f"{title} - Shaft geometry")
    ax.grid(True)
    fig.tight_layout()
    fig.savefig(f"{prefix}_geometry.png", dpi=200)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.plot(x, M)
    ax.axhline(0, linewidth=1)
    for r in Rloc:
        ax.axvline(r, linestyle="--", linewidth=1)
    for loc, load in zip(Floc, F):
        ax.axvline(loc, linestyle=":", linewidth=1)
        ax.text(loc, 0.02 * np.max(np.abs(M)) if np.max(np.abs(M)) > 0 else 0.1,
                f"{load:.1f} lbf", rotation=90, va="bottom", ha="right")
    ax.set_xlabel("x (in)")
    ax.set_ylabel("Moment (lbf-in)")
    ax.set_title(f"{title} - Bending moment")
    ax.grid(True)
    fig.tight_layout()
    fig.savefig(f"{prefix}_moment.png", dpi=200)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.plot(x, y * 1000.0)
    ax.axhline(0, linewidth=1)
    for r in Rloc:
        ax.axvline(r, linestyle="--", linewidth=1)
    for loc in Floc:
        ax.axvline(loc, linestyle=":", linewidth=1)
    ax.set_xlabel("x (in)")
    ax.set_ylabel("Deflection (mil)")
    ax.set_title(f"{title} - Deflection")
    ax.grid(True)
    fig.tight_layout()
    fig.savefig(f"{prefix}_deflection.png", dpi=200)
    plt.close(fig)


def main():
    # --------- Given shaft geometry ----------
    lengths = np.array([0.512, 0.46, 3.55, 4.262], dtype=float)
    #d = np.array([0.591, 0.85, 0.709, 0.591], dtype=float)
    d = np.array([0.6693, (0.6693*1.2*1.2), (0.6693*1.2), 0.6693], dtype=float)
    dloc = np.array([0.0, 0.512, 0.972, 4.522], dtype=float)
    L = float(np.sum(lengths))

    # Bearing locations
    Rloc = np.array([0.256, 8.528], dtype=float)

    # --------- Loads from your problem ----------
    N_TO_LBF = 0.22480894387096

    # Drum load: upward
    drum_force_N = 4509.0
    drum_force_lbf = drum_force_N * N_TO_LBF
    drum_x = 6.272

    # Gear radial force, likely opposite sign to satisfy torque balance.
    # Whether this belongs in the same bending plane depends on gear orientation.
    gear_force_N = 4161.5 # 11433.6 # N
    gear_force_lbf = gear_force_N * N_TO_LBF
    gear_x = 3.19

    # --------- Case 1: drum force only ----------
    F1 = [drum_force_lbf]
    Floc1 = [drum_x]
    x1, y1, dydx1, M1, MdEI1, R1, diam1, EI1 = shaft_deflection_english(F1, Floc1, d, dloc, Rloc, L)

    # --------- Case 2: drum + gear radial force in same plane ----------
    # Sign chosen downward for the gear radial force.
    F2 = [gear_force_lbf, drum_force_lbf]
    Floc2 = [gear_x, drum_x]
    x2, y2, dydx2, M2, MdEI2, R2, diam2, EI2 = shaft_deflection_english(F2, Floc2, d, dloc, Rloc, L)

    print("INPUT SUMMARY")
    print(f"Total shaft length: {L:.3f} in")
    print(f"Section starts dloc: {dloc}")
    print(f"Section diameters d: {d}")
    print(f"Bearing locations Rloc: {Rloc}")
    print()

    print("CASE 1: drum force only")
    print(f"Applied load: +{drum_force_lbf:.2f} lbf at x = {drum_x:.3f} in")
    print(f"Reactions [left, right] = {R1}")
    print(f"Max abs moment = {np.max(np.abs(M1)):.2f} lbf-in")
    print(f"Max abs deflection = {np.max(np.abs(y1))*1000:.3f} mil")
    print()

    print("CASE 2: drum + gear radial load in the same plane")
    print(f"Applied loads: {-gear_force_lbf:.2f} lbf at x = {gear_x:.3f} in, +{drum_force_lbf:.2f} lbf at x = {drum_x:.3f} in")
    print(f"Reactions [left, right] = {R2}")
    print(f"Max abs moment = {np.max(np.abs(M2)):.2f} lbf-in")
    print(f"Max abs deflection = {np.max(np.abs(y2))*1000:.3f} mil")
    print()

    plot_results(x1, y1, M1, diam1, Rloc, Floc1, F1, "Case 1 (drum only)", "case1")
    plot_results(x2, y2, M2, diam2, Rloc, Floc2, F2, "Case 2 (drum + gear in same plane)", "case2")


if __name__ == "__main__":
    main()

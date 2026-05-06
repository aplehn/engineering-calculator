import numpy as np
import matplotlib.pyplot as plt

# ============================================================
# USER INPUTS
# ============================================================

# Elastic modulus for 1045 steel
E = 206e9  # Pa (N/m^2)

D_BEARING_IN = 1.378  # in

# Shaft geometry: diameters [in], lengths [in], left to right
sections = [
    (D_BEARING_IN, 0.827),
    (D_BEARING_IN * 1.2 * 1.2, 1.287),
    (D_BEARING_IN * 1.2, 4.837),
    (D_BEARING_IN, 9.601),
]

# Bearing support locations from left end [in]
x_bearing_left_in = 0.827
x_bearing_right_in = 9.601 - 0.827

# ------------------------------------------------------------
# Applied loads
# Edit these as needed
# ------------------------------------------------------------

# Drum load: magnitude [N] and location [in]
# Positive y is chosen downward here
F_drum_N = 7357.5          # <-- replace with your drum load
x_drum_in = 6.587         # <-- replace with drum load location

# Gear loads at gear center location [in]
x_gear_in = 3.397         # <-- replace with gear location

# From your message:
F_gear_tangential_N = 11433.6   # acts in z-plane
F_gear_radial_N = 4161.5        # acts in y-plane

# Sign convention:
# +y = upward
# +z = arbitrary positive perpendicular direction
# If you want opposite direction, change sign below
loads_y = [
    (x_drum_in, +F_drum_N),
    (x_gear_in, +F_gear_radial_N),
]

loads_z = [
    (x_gear_in, +F_gear_tangential_N),
]

# Number of interpolation points per element for plotting
points_per_element = 40

# ============================================================
# UNIT CONVERSIONS
# ============================================================

IN_TO_M = 0.0254
M_TO_IN = 1.0 / IN_TO_M
M_TO_MIL = 1000.0 / 0.0254  # mil = 0.001 inch

x_bearing_left = x_bearing_left_in * IN_TO_M
x_bearing_right = x_bearing_right_in * IN_TO_M

loads_y = [(x * IN_TO_M, F) for x, F in loads_y]
loads_z = [(x * IN_TO_M, F) for x, F in loads_z]

# Build section boundaries
section_boundaries_in = [0.0]
for d_in, L_in in sections:
    section_boundaries_in.append(section_boundaries_in[-1] + L_in)

shaft_length_in = section_boundaries_in[-1]
shaft_length = shaft_length_in * IN_TO_M

# ============================================================
# HELPER FUNCTIONS
# ============================================================

def section_diameter_m(x_m, sections):
    """Return shaft diameter at location x_m."""
    x_in = x_m * M_TO_IN
    x0 = 0.0
    for d_in, L_in in sections:
        x1 = x0 + L_in
        if x0 <= x_in <= x1 + 1e-12:
            return d_in * IN_TO_M
        x0 = x1
    raise ValueError(f"x = {x_in:.4f} in is outside shaft length.")

def area_moment_circular(d_m):
    """Area moment of inertia for solid circular shaft."""
    return np.pi * d_m**4 / 64.0

def beam_element_stiffness(E, I, L):
    """Euler-Bernoulli beam element stiffness matrix."""
    return (E * I / L**3) * np.array([
        [12,    6*L,   -12,    6*L],
        [6*L, 4*L**2, -6*L, 2*L**2],
        [-12,   -6*L,   12,   -6*L],
        [6*L, 2*L**2, -6*L, 4*L**2]
    ], dtype=float)

def beam_shape_functions(xi, L):
    """
    Hermite cubic beam shape functions.
    xi: local coordinate in [0, L]
    Returns N1, N2, N3, N4 such that:
    w(x) = N1*w1 + N2*th1 + N3*w2 + N4*th2
    """
    s = xi / L
    N1 = 1 - 3*s**2 + 2*s**3
    N2 = L * (s - 2*s**2 + s**3)
    N3 = 3*s**2 - 2*s**3
    N4 = L * (-s**2 + s**3)
    return np.array([N1, N2, N3, N4])

def build_nodes(sections, extra_positions_m):
    """Build sorted unique node list from section boundaries and extra positions."""
    boundaries_m = [0.0]
    total_in = 0.0
    for _, L_in in sections:
        total_in += L_in
        boundaries_m.append(total_in * IN_TO_M)

    nodes = boundaries_m + list(extra_positions_m)
    nodes = np.array(sorted(set(np.round(nodes, 12))))
    return nodes

def assemble_and_solve(nodes, sections, E, point_loads, support_positions):
    """
    Solve beam in one plane.
    DOFs per node: [deflection, rotation]
    Supports restrain deflection only, allow rotation.
    """
    n = len(nodes)
    ndof = 2 * n
    K = np.zeros((ndof, ndof))
    F = np.zeros(ndof)

    # Assemble element stiffness
    for e in range(n - 1):
        x1 = nodes[e]
        x2 = nodes[e + 1]
        L = x2 - x1
        xm = 0.5 * (x1 + x2)
        d = section_diameter_m(xm, sections)
        I = area_moment_circular(d)
        ke = beam_element_stiffness(E, I, L)

        dofs = [2*e, 2*e+1, 2*(e+1), 2*(e+1)+1]
        for i in range(4):
            for j in range(4):
                K[dofs[i], dofs[j]] += ke[i, j]

    # Apply point loads at nodes
    for x_load, P in point_loads:
        idx = np.where(np.isclose(nodes, x_load, atol=1e-12))[0]
        if len(idx) != 1:
            raise ValueError(f"Load at x={x_load*M_TO_IN:.4f} in is not on a node.")
        node = idx[0]
        F[2 * node] += P  # vertical/transverse force DOF

    # Support DOFs: deflection fixed at bearing nodes
    constrained = []
    for x_sup in support_positions:
        idx = np.where(np.isclose(nodes, x_sup, atol=1e-12))[0]
        if len(idx) != 1:
            raise ValueError(f"Support at x={x_sup*M_TO_IN:.4f} in is not on a node.")
        constrained.append(2 * idx[0])

    constrained = np.array(sorted(constrained))
    all_dofs = np.arange(ndof)
    free = np.setdiff1d(all_dofs, constrained)

    # Solve
    K_ff = K[np.ix_(free, free)]
    F_f = F[free]

    u = np.zeros(ndof)
    u[free] = np.linalg.solve(K_ff, F_f)

    # Reactions
    R = K @ u - F

    return u, R, K, F

def interpolate_deflection(nodes, u, points_per_element=40):
    """Return dense x, w arrays for plotting."""
    x_plot = []
    w_plot = []

    for e in range(len(nodes) - 1):
        x1 = nodes[e]
        x2 = nodes[e + 1]
        L = x2 - x1

        dofs = np.array([2*e, 2*e+1, 2*(e+1), 2*(e+1)+1])
        ue = u[dofs]

        xs = np.linspace(0, L, points_per_element, endpoint=False)
        for xi in xs:
            N = beam_shape_functions(xi, L)
            w = N @ ue
            x_plot.append(x1 + xi)
            w_plot.append(w)

    x_plot.append(nodes[-1])
    w_plot.append(u[2*(len(nodes)-1)])

    return np.array(x_plot), np.array(w_plot)

# ============================================================
# MODEL SETUP
# ============================================================

extra_positions = [
    x_bearing_left,
    x_bearing_right,
]

for x, _ in loads_y:
    extra_positions.append(x)

for x, _ in loads_z:
    extra_positions.append(x)

nodes = build_nodes(sections, extra_positions)

# ============================================================
# SOLVE Y-PLANE
# ============================================================

u_y, R_y, _, _ = assemble_and_solve(
    nodes=nodes,
    sections=sections,
    E=E,
    point_loads=loads_y,
    support_positions=[x_bearing_left, x_bearing_right],
)

# ============================================================
# SOLVE Z-PLANE
# ============================================================

u_z, R_z, _, _ = assemble_and_solve(
    nodes=nodes,
    sections=sections,
    E=E,
    point_loads=loads_z,
    support_positions=[x_bearing_left, x_bearing_right],
)

# ============================================================
# EXTRACT BEARING REACTIONS
# ============================================================

def get_support_reaction(nodes, R, x_support):
    idx = np.where(np.isclose(nodes, x_support, atol=1e-12))[0][0]
    return R[2 * idx]

Ry_left = get_support_reaction(nodes, R_y, x_bearing_left)
Ry_right = get_support_reaction(nodes, R_y, x_bearing_right)

Rz_left = get_support_reaction(nodes, R_z, x_bearing_left)
Rz_right = get_support_reaction(nodes, R_z, x_bearing_right)

R_left_total = np.sqrt(Ry_left**2 + Rz_left**2)
R_right_total = np.sqrt(Ry_right**2 + Rz_right**2)

# ============================================================
# DEFLECTION CURVES
# ============================================================

x_y, w_y = interpolate_deflection(nodes, u_y, points_per_element)
x_z, w_z = interpolate_deflection(nodes, u_z, points_per_element)

# Same x-grid because same nodes
w_total = np.sqrt(w_y**2 + w_z**2)

# ============================================================
# RESULTS
# ============================================================

print("\n================ BEARING REACTIONS ================\n")
print("Sign convention:")
print("  +y reaction = positive in y-plane")
print("  +z reaction = positive in z-plane\n")

print(f"Left bearing at x = {x_bearing_left*M_TO_IN:.3f} in")
print(f"  Ry = {Ry_left: .3f} N")
print(f"  Rz = {Rz_left: .3f} N")
print(f"  R_total = {R_left_total: .3f} N\n")

print(f"Right bearing at x = {x_bearing_right*M_TO_IN:.3f} in")
print(f"  Ry = {Ry_right: .3f} N")
print(f"  Rz = {Rz_right: .3f} N")
print(f"  R_total = {R_right_total: .3f} N\n")

max_y_idx = np.argmax(np.abs(w_y))
max_z_idx = np.argmax(np.abs(w_z))
max_tot_idx = np.argmax(w_total)

print("================ MAX DEFLECTIONS ================\n")
print(f"Max |y-plane deflection| = {np.abs(w_y[max_y_idx])*M_TO_MIL: .3f} mil "
      f"at x = {x_y[max_y_idx]*M_TO_IN: .3f} in")

print(f"Max |z-plane deflection| = {np.abs(w_z[max_z_idx])*M_TO_MIL: .3f} mil "
      f"at x = {x_z[max_z_idx]*M_TO_IN: .3f} in")

print(f"Max total deflection    = {w_total[max_tot_idx]*M_TO_MIL: .3f} mil "
      f"at x = {x_y[max_tot_idx]*M_TO_IN: .3f} in")

# ============================================================
# PLOTS
# ============================================================

x_plot_in = x_y * M_TO_IN
w_y_mil = w_y * M_TO_MIL
w_z_mil = w_z * M_TO_MIL
w_total_mil = w_total * M_TO_MIL

plt.figure(figsize=(10, 5))
plt.plot(x_plot_in, w_y_mil, label='y-plane deflection')
plt.axvline(x_bearing_left*M_TO_IN, linestyle='--', label='left bearing')
plt.axvline(x_bearing_right*M_TO_IN, linestyle='--', label='right bearing')
plt.xlabel('Shaft position x [in]')
plt.ylabel('Deflection [mil]')
plt.title('Deflection in y-plane')
plt.grid(True)
plt.legend()
plt.tight_layout()

plt.figure(figsize=(10, 5))
plt.plot(x_plot_in, w_z_mil, label='z-plane deflection')
plt.axvline(x_bearing_left*M_TO_IN, linestyle='--', label='left bearing')
plt.axvline(x_bearing_right*M_TO_IN, linestyle='--', label='right bearing')
plt.xlabel('Shaft position x [in]')
plt.ylabel('Deflection [mil]')
plt.title('Deflection in z-plane')
plt.grid(True)
plt.legend()
plt.tight_layout()

plt.figure(figsize=(10, 5))
plt.plot(x_plot_in, w_total_mil, label='total deflection')
plt.axvline(x_bearing_left*M_TO_IN, linestyle='--', label='left bearing')
plt.axvline(x_bearing_right*M_TO_IN, linestyle='--', label='right bearing')
plt.xlabel('Shaft position x [in]')
plt.ylabel('Deflection [mil]')
plt.title('Total shaft deflection')
plt.xlim(0, 10)
plt.grid(True)
plt.legend()
plt.tight_layout()

plt.show()
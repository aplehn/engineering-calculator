## SYMPY ATTEMPT
#-------

# import sympy as sp

# # Define symbols
# E, I, L, F = sp.symbols('E I L F')

# x = sp.symbols('x')

# y = sp.Function('y')(x)

# # equation
# # E*I*(d^2y/dx^2)/(1+(dy/dx)^2)^(3/2) = F*(L-x)
# LHS = E * I * sp.diff(y, x, 2) / (1 + sp.diff(y, x)**2)**(sp.Rational(3, 2))
# RHS = F * (L - x)

# LHS_1 = sp.integrate(LHS, x)
# RHS_1 = sp.integrate(RHS, x)

# print("LHS integrated:", LHS_1)
# print("RHS integrated:", RHS_1)

# ------------
# Numerical solution for single force
# ------------

# import numpy as np
# from scipy.integrate import solve_ivp
# import matplotlib.pyplot as plt

# # Parameters
# F = np.array([0.001, 0.002, 0.004, 0.008, 0.016, 0.032, 0.064, 0.128, 0.25, 0.5, 1.0])      # force (N)
# L = 150.0*10**-3      # beam length (m)
# E = 3.5e9    # Young's modulus (Pa)

# h = 1.0*10**-3   # beam height (m)
# b = 10.0*10**-3   # beam width (m)

# I = (b * h**3) / 12  # moment of inertia (m^4)

# # ODE system
# def beam_ode(s, state, force):
#     theta, x, y = state
    
#     dtheta_ds = force*(L - x)/(E*I)
#     dx_ds = np.cos(theta)
#     dy_ds = np.sin(theta)
    
#     return [dtheta_ds, dx_ds, dy_ds]

# # Initial conditions
# state0 = [0, 0, 0]

# # Solve
# for force in F:
#     sol = solve_ivp(beam_ode, [0, L], state0, max_step=0.001, args=(force,))

# theta = sol.y[0]
# x = sol.y[1]
# y = sol.y[2]

# # Plot beam shape
# plt.plot(x, y)
# plt.xlabel("x")
# plt.ylabel("y")
# plt.title("Large Deflection Beam Shape")
# plt.axis("equal")
# plt.show()

# plt.table()

# # Tip deflection
# print("Tip deflection:", y[-1])

# ---------
# Numerical solution for multiple applied forces
# ---------

import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt

# Parameters
F = np.array([0.001, 0.002, 0.004, 0.008, 0.016, 0.032, 0.064, 0.128, 0.25, 0.5, 1.0])
L = 150.0e-3
E = 3.5e9

h = 1.0e-3
b = 10.0e-3
I = (b*h**3)/12

# ODE system
def beam_ode(s, state, force):
    theta, x, y = state
    
    dtheta_ds = force*(L-x)/(E*I)
    dx_ds = np.cos(theta)
    dy_ds = np.sin(theta)
    
    return [dtheta_ds, dx_ds, dy_ds]

state0 = [0,0,0]

solutions = []
min_deflections = []
max_deflections = []
avg_deflections = []
tip_deflections = []

# Solve for each force
for force in F:

    sol = solve_ivp(
        beam_ode,
        [0,L],
        state0,
        args=(force,),
        max_step=0.001
    )

    solutions.append(sol)

    y = sol.y[2]

    min_deflections.append(np.min(y))
    max_deflections.append(np.max(y))
    avg_deflections.append(np.mean(y))
    tip_deflections.append(y[-1])

# Plot beam shapes
plt.figure()

for i, sol in enumerate(solutions):
    x = sol.y[1]
    y = sol.y[2]
    plt.plot(x,y,label=f"F={F[i]} N")

plt.xlabel("x (m)")
plt.ylabel("y (m)")
plt.title("Large Deflection Beam Shapes")
plt.axis("equal")
plt.legend()
plt.show()

# Create table data
table_data = []

for i in range(len(F)):
    table_data.append([
        f"{F[i]:.3f}",
        f"{min_deflections[i]:.3e}",
        f"{max_deflections[i]:.3e}",
        f"{avg_deflections[i]:.3e}",
        f"{tip_deflections[i]:.3e}"
    ])

column_labels = [
    "Force (N)",
    "Min Deflection (m)",
    "Max Deflection (m)",
    "Avg Deflection (m)",
    "Tip Deflection (m)"
]

# Plot table
fig, ax = plt.subplots()
ax.axis('off')

table = ax.table(
    cellText=table_data,
    colLabels=column_labels,
    loc='center'
)

table.auto_set_font_size(False)
table.set_fontsize(10)
table.scale(1.2,1.2)

plt.title("Beam Deflection Statistics")
plt.show()
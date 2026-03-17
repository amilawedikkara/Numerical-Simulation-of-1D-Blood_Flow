import numpy as np
import matplotlib.pyplot as plt


# Manufactured solution test
# A_t + Q_z = S1
# Q_t + c^2 A_z = S2

# Manufactured exact solution: 
# # A(z,t) = (1+t) sin(2 pi z) 
# # Q(z,t) = (1+t) cos(2 pi z) 
def exact_solution(z, t):
    A = (1.0 + t) * np.sin(2.0 * np.pi * z)
    Q = (1.0 + t) * np.cos(2.0 * np.pi * z)
    return A, Q


# Source terms
def source_terms(z, t, c):
    S1 = (1.0 - 2.0 * np.pi * (1.0 + t)) * np.sin(2.0 * np.pi * z)
    S2 = (1.0 + 2.0 * np.pi * c**2 * (1.0 + t)) * np.cos(2.0 * np.pi * z)
    return S1, S2


# Left boundary condition
def inlet_bc(A, Q, z, t, c):
    Wm = Q[1] - c * A[1]
    A_ex, Q_ex = exact_solution(z, t)
    Wp_exact = Q_ex[0] + c * A_ex[0]

    A[0] = (Wp_exact - Wm) / (2.0 * c)
    Q[0] = (Wp_exact + Wm) / 2.0
    return A, Q


# Right boundary condition
def outlet_bc(A, Q, z, t, c):
    Wp = Q[-2] + c * A[-2]
    A_ex, Q_ex = exact_solution(z, t)
    Wm_exact = Q_ex[-1] - c * A_ex[-1]

    A[-1] = (Wp - Wm_exact) / (2.0 * c)
    Q[-1] = (Wp + Wm_exact) / 2.0
    return A, Q


# Apply boundary conditions
def apply_bc(A, Q, z, t, c):
    A, Q = inlet_bc(A, Q, z, t, c)
    A, Q = outlet_bc(A, Q, z, t, c)
    return A, Q


# One Lax-Wendroff step
def lax_wendroff_step(A, Q, z, t, c, dz, dt):
    N = len(A)

    A, Q = apply_bc(A, Q, z, t, c)

    S1, S2 = source_terms(z, t, c)

    A_half = np.zeros(N - 1)
    Q_half = np.zeros(N - 1)

    # Half-step values
    for i in range(N - 1):
        S1_half = 0.5 * (S1[i] + S1[i + 1])
        S2_half = 0.5 * (S2[i] + S2[i + 1])

        A_half[i] = (
            0.5 * (A[i] + A[i + 1])
            - 0.5 * dt * (Q[i + 1] - Q[i]) / dz
            + 0.5 * dt * S1_half
        )

        Q_half[i] = (
            0.5 * (Q[i] + Q[i + 1])
            - 0.5 * dt * c**2 * (A[i + 1] - A[i]) / dz
            + 0.5 * dt * S2_half
        )

    A_new = A.copy()
    Q_new = Q.copy()

    S1_new, S2_new = source_terms(z, t + dt, c)

    # Update interior points
    for i in range(1, N - 1):
        A_new[i] = (
            A[i]
            - dt * (Q_half[i] - Q_half[i - 1]) / dz
            + dt * S1_new[i]
        )

        Q_new[i] = (
            Q[i]
            - dt * c**2 * (A_half[i] - A_half[i - 1]) / dz
            + dt * S2_new[i]
        )

    A_new, Q_new = apply_bc(A_new, Q_new, z, t + dt, c)

    return A_new, Q_new


# Run simulation
def run_simulation(c=1.0, L=1.0, N=201, T=0.2, CFL=0.5):
    z = np.linspace(0.0, L, N)
    dz = z[1] - z[0]

    dt = CFL * dz / c
    Nt = int(np.ceil(T / dt))
    dt = T / Nt

    A, Q = exact_solution(z, 0.0)

    t = 0.0
    for _ in range(Nt):
        A, Q = lax_wendroff_step(A, Q, z, t, c, dz, dt)
        t += dt

    return z, dz, A, Q


# Compute error
def compute_error(num, exact, dz):
    error = num - exact
    L2 = np.sqrt(dz * np.sum(error**2))
    Linf = np.max(np.abs(error))
    return L2, Linf


# Plot numerical and exact solution
def plot_numerical_vs_analytical():
    c = 1.0
    L = 1.0
    N = 201
    T = 0.2
    CFL = 0.5

    z, dz, A_num, Q_num = run_simulation(c, L, N, T, CFL)
    A_ex, Q_ex = exact_solution(z, T)

    A_L2, A_Linf = compute_error(A_num, A_ex, dz)
    Q_L2, Q_Linf = compute_error(Q_num, Q_ex, dz)

    print("Numerical vs exact comparison")
    print(f"A: L2   = {A_L2:.6e}")
    print(f"A: Linf = {A_Linf:.6e}")
    print(f"Q: L2   = {Q_L2:.6e}")
    print(f"Q: Linf = {Q_Linf:.6e}")

    plt.figure(figsize=(10, 4))
    plt.plot(z, A_num, label="Numerical A", linewidth=2)
    plt.plot(z, A_ex, "--", label="Exact A", linewidth=2)
    plt.xlabel("z")
    plt.ylabel("A(z,T)")
    plt.title("Numerical vs Exact Solution for A")
    plt.grid(True)
    plt.legend()
    plt.show()

    plt.figure(figsize=(10, 4))
    plt.plot(z, Q_num, label="Numerical Q", linewidth=2)
    plt.plot(z, Q_ex, "--", label="Exact Q", linewidth=2)
    plt.xlabel("z")
    plt.ylabel("Q(z,T)")
    plt.title("Numerical vs Exact Solution for Q")
    plt.grid(True)
    plt.legend()
    plt.show()


# Plot error vs grid size
def plot_loglog_error_vs_grid():
    c = 1.0
    L = 1.0
    T = 0.2
    CFL = 0.5

    Ns = [21, 41, 81, 161, 321, 641, 1201]

    dz_list = []
    A_errors = []
    Q_errors = []

    for N in Ns:
        z, dz, A_num, Q_num = run_simulation(c, L, N, T, CFL)
        A_ex, Q_ex = exact_solution(z, T)

        A_L2, _ = compute_error(A_num, A_ex, dz)
        Q_L2, _ = compute_error(Q_num, Q_ex, dz)

        dz_list.append(dz)
        A_errors.append(A_L2)
        Q_errors.append(Q_L2)

        print(f"N = {N:4d}, dz = {dz:.6e}, A_L2 = {A_L2:.6e}, Q_L2 = {Q_L2:.6e}")

    dz_list = np.array(dz_list)
    A_errors = np.array(A_errors)
    Q_errors = np.array(Q_errors)

    A_orders = np.log(A_errors[:-1] / A_errors[1:]) / np.log(dz_list[:-1] / dz_list[1:])
    Q_orders = np.log(Q_errors[:-1] / Q_errors[1:]) / np.log(dz_list[:-1] / dz_list[1:])

    print("\nObserved orders")
    for i in range(len(A_orders)):
        print(
            f"{Ns[i]:4d} -> {Ns[i+1]:4d} : "
            f"A order = {A_orders[i]:.4f}, "
            f"Q order = {Q_orders[i]:.4f}"
        )

    ref = A_errors[0] * (dz_list / dz_list[0])**2

    plt.figure(figsize=(7, 5))
    plt.loglog(dz_list, A_errors, "o-", label="A L2 error", linewidth=2)
    plt.loglog(dz_list, Q_errors, "s-", label="Q L2 error", linewidth=2)
    plt.loglog(dz_list, ref, "--", label="Slope 2 reference", linewidth=2)

    plt.gca().invert_xaxis()
    plt.xlabel("Grid size dz")
    plt.ylabel("L2 error")
    plt.title("Log-log Error vs Grid Size")
    plt.grid(True, which="both")
    plt.legend()
    plt.show()


# Main part
if __name__ == "__main__":
    plot_numerical_vs_analytical()
    plot_loglog_error_vs_grid()
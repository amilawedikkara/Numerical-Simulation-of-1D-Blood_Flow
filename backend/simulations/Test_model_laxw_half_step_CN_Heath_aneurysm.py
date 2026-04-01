import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider

# Equation (11) solver with Table 1-based PHYSICAL parameters
# ============================================================
# Solves the linearized system according to the below equations:
#
#   Q_t - D(z) Q_zz + c(z)^2 A_z = -gamma(z) Q
#   A_t + Q_z = 0
#
# Numerical method used here:
#   1) Lax-Wendroff half-step for the hyperbolic/wave part
#   2) Crank-Nicolson for the aneurysm diffusion term in Q
#   3) Gaussian inlet pressure pulse converted to inlet area by
#          A_tilde_in(t) = p_in(t) / alpha_h
#      because A and Q here are perturbations about the resting state.
#
#   Coefficients: (considered according to the research paper's formulas and Table 1 values)
#   alpha = E h / (2 pi r^3)
#   beta  = mu_wall h / (2 pi r^3)
#   D     = beta Aref / rho
#   c^2   = alpha Aref / rho
#   gamma = 8 pi mu / (rho Aref)
#
# IMPORTANT ASSUMPTIONS / LIMITATIONS
# -----------------------------------
# 1) 
#    table 1 given Dref = 3.0 mm is interpreted as the healthy diameter, 
#    and the aneurysm diameter is assumed to be 6.0 mm.:
#       Dref_h_mm = 3.0   
#       Dref_a_mm = 6.0   ; Assumed
#
# 2) Table 1 shows wall thickness as "1 - 5 x 10^-4" m.
#    Here it is assumed as h = 1.5e-4 m.
#
# 3) outlet boundary condition and pressure pulse were considered as follows:,
#    
#       - Gaussian pressure pulse at the inlet
#       - simple characteristic / zero-gradient outlet
#
# 4) system considered that at the rest state:
#       A(z,0) = 0,  Q(z,0) = 0   for the perturbation variables.
#
# ============================================================


def gaussian_pressure_pulse(t, P0=600.0, t0=0.10, sigma_t=0.025):
    """Gaussian inlet pressure perturbation [Pa]."""
    return P0 * np.exp(-((t - t0) / sigma_t) ** 2)



def physical_parameters(
    
    T_FINAL=3.0,
    dz=1.0e-3,
    dt=1.0e-5,
    E=1.5e6,
    h=1.5e-4,  
    rho=1060.0,
    mu=3.5e-3,
    eta=0.015,
    L=0.15,
    Dref_h_mm=3.0,
    Dref_a_mm=6.0,   
    za1=0.050,
    za2=0.100,
    P0=600.0,
    t0=0.10,
    sigma_t=0.025,
):
    """
    Build physical parameters for equation (11) from Table 1 wherever possible.

    Using the research paper's formulas:
        alpha = E h / (2 pi r^3)
        beta  = mu_wall h / (2 pi r^3)
        c^2   = alpha Aref / rho
        D     = beta Aref / rho
        gamma = 8 pi mu / (rho Aref)

    We considered that mu_wall = eta * E from the draft note eta = phi0/E which refers to Reference [7]. Therefore,
    Then beta = eta * alpha.
    """
    # Diameters to areas
    r_h = 0.5 * Dref_h_mm * 1.0e-3
    r_a = 0.5 * Dref_a_mm * 1.0e-3
    Aref_h = np.pi * r_h**2
    Aref_a = np.pi * r_a**2

    mu_wall = eta * E 

    # Coefficients from the paper
    alpha_h = E * h / (2.0 * np.pi * r_h**3)
    alpha_a = E * h / (2.0 * np.pi * r_a**3)

    beta_h = 0.0  # healthy segment
    beta_a = mu_wall * h / (2.0 * np.pi * r_a**3)

    c2_h = alpha_h * Aref_h / rho
    c2_a = alpha_a * Aref_a / rho

    D_h = 0.0
    D_a = beta_a * Aref_a / rho

    gamma_h = 8.0 * np.pi * mu / (rho * Aref_h)
    gamma_a = 8.0 * np.pi * mu / (rho * Aref_a)

    # Grid from L and dz using node-based coordinates
    N = int(round(L / dz)) + 1
    z = np.linspace(0.0, L, N)

    return {
        "T_FINAL": T_FINAL,
        "L": L,
        "dz": dz,
        "dt": dt,
        "E": E,
        "h": h,
        "rho": rho,
        "mu": mu,
        "eta": eta,
        "mu_wall": mu_wall,
        "Dref_h_mm": Dref_h_mm,
        "Dref_a_mm": Dref_a_mm,
        "r_h": r_h,
        "r_a": r_a,
        "Aref_h": Aref_h,
        "Aref_a": Aref_a,
        "alpha_h": alpha_h,
        "alpha_a": alpha_a,
        "beta_h": beta_h,
        "beta_a": beta_a,
        "c2_h": c2_h,
        "c2_a": c2_a,
        "c_h": np.sqrt(c2_h),
        "c_a": np.sqrt(c2_a),
        "D_h": D_h,
        "D_a": D_a,
        "gamma_h": gamma_h,
        "gamma_a": gamma_a,
        "za1": za1,
        "za2": za2,
        "z": z,
        "N": N,
        "P0": P0,
        "t0": t0,
        "sigma_t": sigma_t,
    }



def domain_coefficients(z, params):
    """
    Build domain_coefficients c^2(z), D(z), gamma(z), Aref(z), alpha(z).

    Healthy region:
        z < za1  and  z > za2

    Aneurysm region:
        za1 <= z <= za2
    """
    za1 = params["za1"]
    za2 = params["za2"]

    # 1 inside aneurysm, 0 outside
    aneurysm_flag = ((z >= za1) & (z <= za2)).astype(float)

    c2 = params["c2_h"] * (1.0 - aneurysm_flag) + params["c2_a"] * aneurysm_flag
    D = params["D_h"] * (1.0 - aneurysm_flag) + params["D_a"] * aneurysm_flag
    gamma = params["gamma_h"] * (1.0 - aneurysm_flag) + params["gamma_a"] * aneurysm_flag
    Aref = params["Aref_h"] * (1.0 - aneurysm_flag) + params["Aref_a"] * aneurysm_flag
    alpha = params["alpha_h"] * (1.0 - aneurysm_flag) + params["alpha_a"] * aneurysm_flag

    return c2, D, gamma, Aref, alpha, aneurysm_flag


def apply_outer_bc(A, Q, c, t, alpha_h, pressure_func, outlet_bc="characteristic"):
    """
    Left boundary:
      prescribe pressure perturbation p_in(t), then use
          A_in_tilde = p_in / alpha_h
      and obtain Q from characteristic compatibility.

    Right boundary:
      simple characteristic outflow or zero-gradient.
    """
    A = A.copy()
    Q = Q.copy()

    # ----- Inlet -----
    cL = max(c[1], 1.0e-14)
    p_in = pressure_func(t)
    A_in = p_in / alpha_h  
    Wm_left = Q[1] - cL * A[1]
    A[0] = A_in
    Q[0] = Wm_left + cL * A[0]

    # ----- Outlet -----
    if outlet_bc == "neumann":
        A[-1] = A[-2]
        Q[-1] = Q[-2]
        return A, Q

    if outlet_bc == "characteristic":
        cR = max(c[-2], 1.0e-14)
        Wp_right = Q[-2] + cR * A[-2]
        Wm_right = 0.0
        Q[-1] = 0.5 * (Wp_right + Wm_right)
        A[-1] = (Wp_right - Wm_right) / (2.0 * cR)
        return A, Q


def lax_wendroff_hyperbolic_step(
    A,
    Q,
    c2,
    gamma,
    dz,
    dt,
    t,
    alpha_h,
    pressure_func,
    outlet_bc="characteristic",
):
    """
    Lax-Wendroff half-step for
        A_t + Q_z = 0
        Q_t + (c^2 A)_z = -gamma Q
    with variable c(z), gamma(z).
    """
    c = np.sqrt(np.maximum(c2, 0.0))
    A, Q = apply_outer_bc(A, Q, c, t, alpha_h, pressure_func, outlet_bc)

    N = len(A)
    c2_face = 0.5 * (c2[:-1] + c2[1:])
    gamma_face = 0.5 * (gamma[:-1] + gamma[1:])

    A_half = np.zeros(N - 1)
    Q_half = np.zeros(N - 1)

    A_half[:] = 0.5 * (A[:-1] + A[1:]) - 0.5 * dt * (Q[1:] - Q[:-1]) / dz

    Q_half[:] = (
        0.5 * (Q[:-1] + Q[1:])
        - 0.5 * dt * c2_face * (A[1:] - A[:-1]) / dz
        - 0.5 * dt * gamma_face * 0.5 * (Q[:-1] + Q[1:])
    )

    A_new = A.copy()
    Q_star = Q.copy()

    A_new[1:-1] = A[1:-1] - dt * (Q_half[1:] - Q_half[:-1]) / dz

    flux = c2_face * A_half
    Q_star[1:-1] = (
        Q[1:-1]
        - dt * (flux[1:] - flux[:-1]) / dz
        - dt * gamma[1:-1] * 0.5 * (Q_half[1:] + Q_half[:-1])
    )

    A_new, Q_star = apply_outer_bc(
        A_new, Q_star, c, t + dt, alpha_h, pressure_func, outlet_bc
    )
    return A_new, Q_star



def diffusion_cn_step(Q_star, D, dz, dt):
    """
    Crank-Nicolson step for
        Q_t = d/dz ( D(z) dQ/dz )

    D = 0 in the healthy region, so the diffusion is active only
    in the aneurysm zone.
    """
    if np.allclose(D, 0.0):
        return Q_star.copy()

    N = len(Q_star)
    if N < 3:
        return Q_star.copy()

    Qs = Q_star.copy()
    Qs[0] = Qs[1]
    Qs[-1] = Qs[-2]

    m = N - 2
    D_face = 0.5 * (D[:-1] + D[1:])

    lower = np.zeros(m)
    diag = np.ones(m)
    upper = np.zeros(m)
    rhs = np.zeros(m)

    for j in range(m):
        i = j + 1
        dL = D_face[i - 1] if i > 1 else 0.0
        dR = D_face[i] if i < N - 2 else 0.0

        rL = 0.5 * dt * dL / dz**2
        rR = 0.5 * dt * dR / dz**2

        diag[j] = 1.0 + rL + rR
        if j > 0:
            lower[j] = -rL
        if j < m - 1:
            upper[j] = -rR

        LQs = (dR * (Qs[i + 1] - Qs[i]) - dL * (Qs[i] - Qs[i - 1])) / dz**2
        rhs[j] = Qs[i] + 0.5 * dt * LQs

    # Thomas algorithm
    cprime = np.zeros(m)
    dprime = np.zeros(m)

    cprime[0] = upper[0] / diag[0] if m > 1 else 0.0
    dprime[0] = rhs[0] / diag[0]

    for j in range(1, m):
        denom = diag[j] - lower[j] * cprime[j - 1]
        cprime[j] = upper[j] / denom if j < m - 1 else 0.0
        dprime[j] = (rhs[j] - lower[j] * dprime[j - 1]) / denom

    x = np.zeros(m)
    x[-1] = dprime[-1]
    for j in range(m - 2, -1, -1):
        x[j] = dprime[j] - cprime[j] * x[j + 1]

    Q_new = Qs.copy()
    Q_new[1:-1] = x
    Q_new[0] = Q_new[1]
    Q_new[-1] = Q_new[-2]
    return Q_new



def one_time_step(
    A,
    Q,
    c2,
    D,
    gamma,
    dz,
    dt,
    t,
    alpha_h,
    pressure_func,
    outlet_bc="characteristic",
):
    A_star, Q_star = lax_wendroff_hyperbolic_step(
        A, Q, c2, gamma, dz, dt, t, alpha_h, pressure_func, outlet_bc
    )
    Q_new = diffusion_cn_step(Q_star, D, dz, dt)
    c = np.sqrt(np.maximum(c2, 0.0))
    A_new, Q_new = apply_outer_bc(
        A_star, Q_new, c, t + dt, alpha_h, pressure_func, outlet_bc
    )
    return A_new, Q_new



def run_simulation_physical(
    *,
    params=None,
    use_table_dt=True,
    CFL=0.45,
    outlet_bc="characteristic",
    snap_every=1000,
):
    """
    Run the equation (11) simulation with physical Table 1-based coefficients.

    """
    if params is None:
        params = physical_parameters()

    z = params["z"]
    dz = params["dz"]
    T_FINAL = params["T_FINAL"]

    c2, D, gamma, Aref, alpha, aneurysm_flag = domain_coefficients(z, params)

    cmax = np.max(np.sqrt(c2))
    dt_cfl = CFL * dz / cmax
    dt = min(params["dt"], dt_cfl) if use_table_dt else dt_cfl

    Nt = int(np.ceil(T_FINAL / dt))
    dt = T_FINAL / Nt

    def pressure_func(t):
        return gaussian_pressure_pulse(
            t,
            P0=params["P0"],
            t0=params["t0"],
            sigma_t=params["sigma_t"],
        )

    # Linearized perturbation variables
    A = np.zeros_like(z)
    Q = np.zeros_like(z)

    # Apply inlet once at t=0
    c = np.sqrt(np.maximum(c2, 0.0))
    A, Q = apply_outer_bc(A, Q, c, 0.0, params["alpha_h"], pressure_func, outlet_bc)

    A_snap = [A.copy()]
    Q_snap = [Q.copy()]
    A_abs_snap = [Aref + A]
    times = [0.0]
    p_in_hist = [pressure_func(0.0)]

    t = 0.0
    for n in range(1, Nt + 1):
        A, Q = one_time_step(
            A,
            Q,
            c2,
            D,
            gamma,
            dz,
            dt,
            t,
            params["alpha_h"],
            pressure_func,
            outlet_bc,
        )
        t = n * dt

        if (n % snap_every == 0) or (n == Nt):
            A_snap.append(A.copy())
            Q_snap.append(Q.copy())
            A_abs_snap.append(Aref + A)
            times.append(t)
            p_in_hist.append(pressure_func(t))

    return {
        "z": z,
        "times": np.array(times),
        "A_snap": np.array(A_snap),
        "Q_snap": np.array(Q_snap),
        "A_abs_snap": np.array(A_abs_snap),
        "p_in_hist": np.array(p_in_hist),
        "aneurysm_flag": aneurysm_flag,
        "c2": c2,
        "D": D,
        "gamma": gamma,
        "Aref": Aref,
        "alpha": alpha,
        "dz": dz,
        "dt": dt,
        "Nt": Nt,
        "params": params,
        "dt_cfl": dt_cfl,
    }



def print_parameter_summary(result):
    p = result["params"]
    c2 = result["c2"]
    D = result["D"]
    gamma = result["gamma"]

    print("=" * 72)
    print("simulation with Table 1-based physical coefficients")
    print("=" * 72)
    print(f"L            = {p['L']:.6f} m")
    print(f"dz           = {p['dz']:.6e} m")
    print(f"N            = {p['N']}")
    print(f"T_FINAL      = {p['T_FINAL']:.6f} s")
    print(f"dt           = {p['dt']:.6e} s")
    print(f"dt_used      = {result['dt']:.6e} s")
    print(f"dt_CFL       = {result['dt_cfl']:.6e} s")
    print(f"Nt           = {result['Nt']}")
    print("-")
    print(f"rho          = {p['rho']:.3f} kg/m^3")
    print(f"mu           = {p['mu']:.6e} Pa.s")
    print(f"E            = {p['E']:.6e} Pa")
    print(f"h            = {p['h']:.6e} m   ")
    print(f"eta          = {p['eta']:.6e} s")
    print(f"mu_wall=etaE = {p['mu_wall']:.6e} Pa.s")
    print("-")
    print(f"Dref_h       = {p['Dref_h_mm']:.3f} mm")
    print(f"Dref_a       = {p['Dref_a_mm']:.3f} mm   ")
    print(f"Aref_h       = {p['Aref_h']:.6e} m^2")
    print(f"Aref_a       = {p['Aref_a']:.6e} m^2")
    print(f"alpha_h      = {p['alpha_h']:.6e} Pa/m^2")
    print(f"alpha_a      = {p['alpha_a']:.6e} Pa/m^2")
    print(f"beta_a       = {p['beta_a']:.6e} Pa.s/m^2")
    print(f"c_h          = {p['c_h']:.6f} m/s")
    print(f"c_a          = {p['c_a']:.6f} m/s")
    print(f"D_a          = {p['D_a']:.6e} m^2/s")
    print(f"gamma_h      = {p['gamma_h']:.6e} 1/s")
    print(f"gamma_a      = {p['gamma_a']:.6e} 1/s")
    print("-")
    print(f"max(c)       = {np.max(np.sqrt(c2)):.6f} m/s")
    print(f"max(D)       = {np.max(D):.6e} m^2/s")
    print(f"max(gamma)   = {np.max(gamma):.6e} 1/s")
    print("=" * 72)



def visualize(result):
    z = result["z"]
    times = result["times"]
    A_snap = result["A_snap"]
    Q_snap = result["Q_snap"]
    A_abs_snap = result["A_abs_snap"]
    p_in_hist = result["p_in_hist"]
    aneurysm_flag = result["aneurysm_flag"]
    c2 = result["c2"]
    D = result["D"]
    gamma = result["gamma"]
    params = result["params"]

    idx = np.where(aneurysm_flag > 0.5)[0]
    za1 = z[idx[0]] if len(idx) else z[0]
    za2 = z[idx[-1]] if len(idx) else z[0]

    fig = plt.figure(figsize=(12.0, 8.2))

    # --- perturbation view ---
    ax = plt.axes([0.08, 0.62, 0.86, 0.23])
    line_A, = ax.plot(z, A_snap[0], lw=2.0, label="Area perturbation A~ [m^2]")
    line_Q, = ax.plot(z, Q_snap[0], lw=2.0, label="Flow perturbation Q~ [m^3/s]")
    ax.axvspan(za1, za2, alpha=0.15, color="red", label="Aneurysm region")
    ax.set_xlabel("Axial position z [m]")
    ax.set_ylabel("Perturbation")
    ax.set_title("LW half-step + Crank–Nicolson + Gaussian inlet pressure pulse")
    ax.grid(True, alpha=0.35)
    ax.legend(loc="upper right")
    ymin = 1.1 * min(np.min(A_snap), np.min(Q_snap), -1.0e-14)
    ymax = 1.1 * max(np.max(A_snap), np.max(Q_snap), 1.0e-14)
    if abs(ymax - ymin) < 1.0e-14:
        ymin, ymax = -1.0, 1.0
    ax.set_ylim(ymin, ymax)

    # --- absolute radius view ---
    ax_tube = plt.axes([0.08, 0.39, 0.86, 0.15])
    ax_tube.axvspan(za1, za2, alpha=0.15, color="red")
    r_abs = np.sqrt(np.maximum(A_abs_snap[0], 1.0e-18) / np.pi)
    tube_top, = ax_tube.plot(z, r_abs, lw=2.5, label="Upper wall")
    tube_bottom, = ax_tube.plot(z, -r_abs, lw=2.5, label="Lower wall")
    ax_tube.set_xlim(z[0], z[-1])
    rmax = 1.2 * np.max(np.sqrt(np.max(A_abs_snap, axis=0) / np.pi))
    ax_tube.set_ylim(-rmax, rmax)
    ax_tube.set_title("Absolute radius view from A_ref + A~")
    ax_tube.set_ylabel("Radius [m]")
    ax_tube.grid(True, alpha=0.3)

    # --- inlet pressure history ---
    ax_pin = plt.axes([0.08, 0.23, 0.40, 0.10])
    ax_pin.plot(times, p_in_hist, lw=2.0)
    time_marker = ax_pin.axvline(times[0], linestyle="--", lw=1.5)
    ax_pin.set_xlim(times[0], times[-1])
    pin_max = max(np.max(np.abs(p_in_hist)), 1.0e-12)
    ax_pin.set_ylim(-0.1 * pin_max, 1.15 * pin_max)
    ax_pin.set_title("Gaussian inlet pressure pulse")
    ax_pin.set_xlabel("Time [s]")
    ax_pin.set_ylabel("p_in [Pa]")
    ax_pin.grid(True, alpha=0.3)


    # --- time slider ---
    ax_time = plt.axes([0.15, 0.08, 0.70, 0.035])
    slider = Slider(ax_time, "Time [s]", times[0], times[-1], valinit=times[0])

    def update(val):
        i = np.argmin(np.abs(times - val))
        line_A.set_ydata(A_snap[i])
        line_Q.set_ydata(Q_snap[i])

        r_abs = np.sqrt(np.maximum(A_abs_snap[i], 1.0e-18) / np.pi)
        tube_top.set_ydata(r_abs)
        tube_bottom.set_ydata(-r_abs)

        time_marker.set_xdata([times[i], times[i]])
        fig.canvas.draw_idle()

    slider.on_changed(update)
    plt.show()


if __name__ == "__main__":
    params = physical_parameters(
        T_FINAL=3.0,
        dz=1.0e-3,
        dt=1.0e-5,
        E=1.5e6,
        h=1.5e-4,
        rho=1060.0,
        mu=3.5e-3,
        eta=0.015,
        L=0.15,
        Dref_h_mm=3.0,
        Dref_a_mm=6.0,   
        za1=0.050,
        za2=0.100,
        P0=600.0,
        t0=0.10,
        sigma_t=0.025,
    )

    result = run_simulation_physical(
        params=params,
        use_table_dt=True,
        CFL=0.45,
        outlet_bc="characteristic",
        snap_every=1000,
    )

    print_parameter_summary(result)
    visualize(result)

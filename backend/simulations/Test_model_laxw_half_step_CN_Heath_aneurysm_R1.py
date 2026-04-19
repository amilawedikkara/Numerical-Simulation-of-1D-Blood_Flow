import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider
from scipy.sparse import diags
from scipy.sparse.linalg import factorized

# ============================================================
# EQUATION (11) FINITE-DIFFERENCE SOLVER

# ============================================================
#
# Governing linearized system (Equation 11):
#
#   Q_t - D Q_zz + c^2 A_z = -gamma Q
#   A_t + Q_z = 0
#
# Numerical splitting used:
#   1) half-step Lax-Wendroff for the wave part
#   2) exact exponential damping for -gamma Q
#   3) Crank-Nicolson for the aneurysm diffusion term D Q_zz
#
# ------------------------------------------------------------
# INTERFACE CONDITIONS USED AT z = za1 AND z = za2
# ------------------------------------------------------------
#
# In this code, the transmission laws are chosen as:
#
#   (1) continuity of flow
#           Q^- = Q^+ = q*
#
#   (2) continuity of full linearized pressure
#           p'^- = p'^+
#
#       healthy side:
#           p' = alpha_h A'
#
#       aneurysm side:
#           p' = alpha_a A' + beta_a A_t'
#              = alpha_a A' - beta_a Q_z'
#
#   (3) area continuity is NOT imposed
#
# IMPORTANT MODELING NOTE:
#
# We do not use a separate diffusive-flux matching condition
# at the two interfaces in this split FDM solver.
#
# Instead, at each interface we use:
#   - continuity of flow
#   - continuity of full linearized pressure
#
# For the diffusion step inside the aneurysm,
# the current interface flow values are used as boundary values
# for the aneurysm interior.
#
# ------------------------------------------------------------
# HOW THIS IS IMPLEMENTED
# ------------------------------------------------------------
#
# The full vessel is divided into three parts:
#
#   left healthy region
#   aneurysm region
#   right healthy region
#
# The interface nodes are kept separate in neighboring regions.
# This is done because area continuity is not imposed.
#
# At each time step:
#
#   0) update boundary and interface values
#   1) apply Lax-Wendroff update inside each region
#   2) update boundary and interface values again
#   3) apply damping to interior Q values
#   4) update boundary and interface values again
#   5) solve diffusion only inside the aneurysm interior
#      using the current interface Q values as boundary values
#   6) update boundary and interface values again
#
# So, at the end of each time step, the solution satisfies
# the chosen interface conditions.


def gaussian_pressure_pulse(t, P0=600.0, t0=0.10, sigma_t=0.025):
    """Gaussian inlet pressure perturbation [Pa]."""
    return P0 * np.exp(-((t - t0) / sigma_t) ** 2)


def physical_parameters_fd(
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
    create all the needed physical values for the simulation on a grid whose values are stored at the nodes

    Coefficients:
        alpha = E h / (2 pi r^3)
        beta  = mu_wall h / (2 pi r^3)
        c^2   = alpha Aref / rho
        D     = beta  Aref / rho
        gamma = 8 pi mu / (rho Aref)

    Healthy segment:
        beta_h = 0, D_h = 0

    Aneurysm segment:
        beta_a > 0, D_a > 0
    """
    r_h = 0.5 * Dref_h_mm * 1.0e-3
    r_a = 0.5 * Dref_a_mm * 1.0e-3

    Aref_h = np.pi * r_h**2
    Aref_a = np.pi * r_a**2

    mu_wall = eta * E

    alpha_h = E * h / (2.0 * np.pi * r_h**3)
    alpha_a = E * h / (2.0 * np.pi * r_a**3)

    beta_h = 0.0
    beta_a = mu_wall * h / (2.0 * np.pi * r_a**3)

    c2_h = alpha_h * Aref_h / rho
    c2_a = alpha_a * Aref_a / rho

    D_h = 0.0
    D_a = beta_a * Aref_a / rho

    gamma_h = 8.0 * np.pi * mu / (rho * Aref_h)
    gamma_a = 8.0 * np.pi * mu / (rho * Aref_a)

    N = int(round(L / dz))
    if N < 12:
        raise ValueError("Grid too small. Increase L/dz.")

    z = np.linspace(0.0, L, N + 1)

    # Snap interface positions to grid nodes
    iL = int(round(za1 / dz))
    iR = int(round(za2 / dz))

    iL = max(3, min(iL, N - 6))
    iR = max(iL + 4, min(iR, N - 3))

    za1_snap = z[iL]
    za2_snap = z[iR]

    if (iL < 3) or ((iR - iL) < 4) or ((N - iR) < 3):
        raise ValueError(
            "Need enough nodes in all three segments. "
            "Increase resolution or adjust za1/za2."
        )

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
        "za1_requested": za1,
        "za2_requested": za2,
        "za1": za1_snap,
        "za2": za2_snap,
        "iL": iL,
        "iR": iR,
        "z": z,
        "N": N,
        "P0": P0,
        "t0": t0,
        "sigma_t": sigma_t,
    }


def segment_grids(params):
    """
    Build three overlapping nodal subdomains:

      left healthy : z[0 : iL+1]
      aneurysm     : z[iL : iR+1]
      right healthy: z[iR : N+1]

    Interface coordinates appear in neighboring segments.
    """
    z = params["z"]
    iL = params["iL"]
    iR = params["iR"]

    zL = z[: iL + 1].copy()
    zA = z[iL : iR + 1].copy()
    zR = z[iR:].copy()

    return zL, zA, zR

# FINITE-DIFFERENCE DERIVATIVES NEEDED AT INTERFACES

def one_sided_qz_left(qb, q1, q2, dz):
    """
    Second-order one-sided derivative at the LEFT aneurysm boundary:

        Q_z(za1^+) ≈ (-3 Q_b + 4 Q_1 - Q_2) / (2 dz)
    """
    return (-3.0 * qb + 4.0 * q1 - q2) / (2.0 * dz)


def one_sided_qz_right(qm2, qm1, qb, dz):
    """
    Second-order one-sided derivative at the RIGHT aneurysm boundary:

        Q_z(za2^-) ≈ (3 Q_b - 4 Q_{m-1} + Q_{m-2}) / (2 dz)
    """
    return (3.0 * qb - 4.0 * qm1 + qm2) / (2.0 * dz)


def central_qz(Q, dz):
    """Second-order Q_z array for aneurysm pressure plotting."""
    qz = np.zeros_like(Q)

    if len(Q) < 3:
        return qz

    qz[0] = one_sided_qz_left(Q[0], Q[1], Q[2], dz)
    qz[-1] = one_sided_qz_right(Q[-3], Q[-2], Q[-1], dz)
    qz[1:-1] = (Q[2:] - Q[:-2]) / (2.0 * dz)

    return qz


# INTERFACE TRANSMISSION SOLVERS

def left_interface_state(A_Lm1, Q_Lm1, A_A1, Q_A1, Q_A2, params):
    """
    Solve the LEFT interface state at z = za1.

    Unknown interface values:
        A_L^* : healthy-side interface area perturbation
        A_A^* : aneurysm-side interface area perturbation
        q^*   : common interface flow

    Conditions used:
      1) outgoing characteristic from left healthy segment
      2) incoming characteristic from aneurysm segment
      3) continuity of full linearized pressure:
             alpha_h A_L = alpha_a A_A - beta_a Q_z(za1^+)

         with
             Q_z(za1^+) ≈ (-3 q + 4 Q_A1 - Q_A2)/(2 dz)
    """
    c_h = params["c_h"]
    c_a = params["c_a"]
    alpha_h = params["alpha_h"]
    alpha_a = params["alpha_a"]
    beta_a = params["beta_a"]
    dz = params["dz"]

    # Incoming characteristic information from neighboring interiors
    Wp_L = Q_Lm1 + c_h * A_Lm1
    Wm_A = Q_A1 - c_a * A_A1

    denom = (alpha_h / c_h) + (alpha_a / c_a) + (3.0 * beta_a / (2.0 * dz))
    const = (
        (alpha_h / c_h) * Wp_L
        + (alpha_a / c_a) * Wm_A
        + beta_a * (4.0 * Q_A1 - Q_A2) / (2.0 * dz)
    )

    q_star = const / denom

    A_L_star = (Wp_L - q_star) / c_h
    A_A_star = (q_star - Wm_A) / c_a

    p_left = alpha_h * A_L_star
    qz_plus = one_sided_qz_left(q_star, Q_A1, Q_A2, dz)
    p_right = alpha_a * A_A_star - beta_a * qz_plus

    return (A_L_star, q_star), (A_A_star, q_star), p_left, p_right


def right_interface_state(A_A1m, Q_A1m, Q_A2m, A_R1, Q_R1, params):
    """
    Solve the RIGHT interface state at z = za2.

    Unknown interface values:
        A_A^* : aneurysm-side interface area perturbation
        A_R^* : healthy-side interface area perturbation
        q^*   : common interface flow

    Conditions used:
      1) outgoing characteristic from aneurysm segment
      2) incoming characteristic from right healthy segment
      3) continuity of full linearized pressure:
             alpha_a A_A - beta_a Q_z(za2^-) = alpha_h A_R

         with
             Q_z(za2^-) ≈ (3 q - 4 Q_A(-2) + Q_A(-3))/(2 dz)
    """
    c_h = params["c_h"]
    c_a = params["c_a"]
    alpha_h = params["alpha_h"]
    alpha_a = params["alpha_a"]
    beta_a = params["beta_a"]
    dz = params["dz"]

    Wp_A = Q_A1m + c_a * A_A1m
    Wm_R = Q_R1 - c_h * A_R1

    denom = (alpha_a / c_a) + (alpha_h / c_h) + (3.0 * beta_a / (2.0 * dz))
    const = (
        (alpha_a / c_a) * Wp_A
        + (alpha_h / c_h) * Wm_R
        + beta_a * (4.0 * Q_A1m - Q_A2m) / (2.0 * dz)
    )

    q_star = const / denom

    A_A_star = (Wp_A - q_star) / c_a
    A_R_star = (q_star - Wm_R) / c_h

    qz_minus = one_sided_qz_right(Q_A2m, Q_A1m, q_star, dz)
    p_left = alpha_a * A_A_star - beta_a * qz_minus
    p_right = alpha_h * A_R_star

    return (A_A_star, q_star), (A_R_star, q_star), p_left, p_right


# EXTERNAL BOUNDARY CONDITIONS

def inlet_boundary_state(A1, Q1, c, alpha, t, pressure_func):
    """
    Inlet boundary:
      prescribe pressure perturbation p_in(t),
      then A_in = p_in / alpha_h,
      and compute Q from characteristic compatibility.
    """
    p_in = pressure_func(t)
    A_b = p_in / alpha
    Wm = Q1 - c * A1
    Q_b = Wm + c * A_b
    return A_b, Q_b


def outlet_boundary_state(Aim1, Qim1, c):
    """
    Outlet boundary:
      simple absorbing characteristic outflow with incoming W- = 0.
    """
    Wp = Qim1 + c * Aim1
    A_b = 0.5 * Wp / c
    Q_b = 0.5 * Wp
    return A_b, Q_b


def apply_boundary_states(A_L, Q_L, A_A, Q_A, A_R, Q_R, params, t, pressure_func):
    """
    Rebuild all external boundary and interface nodes from the chosen physics.

    Interface modeling choice:
      - continuity of flow
      - continuity of full linearized pressure
      - no separate diffusive-flux continuity condition
      - diffusion substep uses interface flow values as Dirichlet data

    """
    # External boundaries
    A_L[0], Q_L[0] = inlet_boundary_state(
        A1=A_L[1],
        Q1=Q_L[1],
        c=params["c_h"],
        alpha=params["alpha_h"],
        t=t,
        pressure_func=pressure_func,
    )

    A_R[-1], Q_R[-1] = outlet_boundary_state(
        Aim1=A_R[-2],
        Qim1=Q_R[-2],
        c=params["c_h"],
    )

    # Left interface
    (A_L_star, Q_L_star), (A_A_star, Q_A_star), pL, pA = left_interface_state(
        A_Lm1=A_L[-2],
        Q_Lm1=Q_L[-2],
        A_A1=A_A[1],
        Q_A1=Q_A[1],
        Q_A2=Q_A[2],
        params=params,
    )
    A_L[-1], Q_L[-1] = A_L_star, Q_L_star
    A_A[0], Q_A[0] = A_A_star, Q_A_star

    # Right interface
    (A_A_star_r, Q_A_star_r), (A_R_star, Q_R_star), pA_r, pR = right_interface_state(
        A_A1m=A_A[-2],
        Q_A1m=Q_A[-2],
        Q_A2m=Q_A[-3],
        A_R1=A_R[1],
        Q_R1=Q_R[1],
        params=params,
    )
    A_A[-1], Q_A[-1] = A_A_star_r, Q_A_star_r
    A_R[0], Q_R[0] = A_R_star, Q_R_star

    return {
        "left": {
            "q_star": Q_L_star,
            "p_left": pL,
            "p_right": pA,
            "A_left_star": A_L_star,
            "A_right_star": A_A_star,
        },
        "right": {
            "q_star": Q_R_star,
            "p_left": pA_r,
            "p_right": pR,
            "A_left_star": A_A_star_r,
            "A_right_star": A_R_star,
        },
    }



# HYPERBOLIC HALF-STEP UPDATE

def lax_wendroff_halfstep_segment(A, Q, c2, dt, dz):
    """
    Half-step Lax-Wendroff update for the wave part:

        A_t + Q_z = 0
        Q_t + c^2 A_z = 0

    Only interior nodes are updated here.
    Boundary/interface nodes are reconstructed separately.
    """
    A_new = A.copy()
    Q_new = Q.copy()

    A_half = 0.5 * (A[:-1] + A[1:]) - 0.5 * (dt / dz) * (Q[1:] - Q[:-1])
    Q_half = 0.5 * (Q[:-1] + Q[1:]) - 0.5 * (dt / dz) * c2 * (A[1:] - A[:-1])

    A_new[1:-1] = A[1:-1] - (dt / dz) * (Q_half[1:] - Q_half[:-1])
    Q_new[1:-1] = Q[1:-1] - (dt / dz) * c2 * (A_half[1:] - A_half[:-1])

    return A_new, Q_new


# DIFFUSION STEP: CN ON ANEURYSM INTERIOR ONLY

def build_diffusion_solver_aneurysm_interior(num_nodes, D, dt, dz):
    """
    Build reusable Crank-Nicolson matrices for aneurysm interior nodes only.

    No separate diffusive-flux continuity condition is imposed.
    during the diffusion step, the current interface flow values
    are used as boundary values for the aneurysm region
    """
    n = num_nodes - 2  

    if (n < 1) or np.isclose(D, 0.0):
        return None

    lam = 0.5 * dt * D / dz**2

    main_A = np.full(n, 1.0 + 2.0 * lam)
    off_A = np.full(n - 1, -lam)

    main_B = np.full(n, 1.0 - 2.0 * lam)
    off_B = np.full(n - 1, lam)

    A_sys = diags([off_A, main_A, off_A], offsets=[-1, 0, 1], format="csc")
    B_sys = diags([off_B, main_B, off_B], offsets=[-1, 0, 1], format="csc")

    solve = factorized(A_sys)

    return {
        "A_sys": A_sys,
        "B_sys": B_sys,
        "solve": solve,
        "lam": lam,
    }


def diffusion_step_aneurysm_interior(Q_A, diffusion_data):
    """
    Crank-Nicolson diffusion step for aneurysm interior only:

        Q_t = D_a Q_zz
        During this diffusion step, the two end flow values of the aneurysm region
        are kept unchanged and used as boundary values.
    """
    if diffusion_data is None:
        return Q_A

    B_sys = diffusion_data["B_sys"]
    solve = diffusion_data["solve"]
    lam = diffusion_data["lam"]

    q_old = Q_A[1:-1].copy()
    rhs = B_sys @ q_old

    # Boundary contributions
    rhs[0] += 2.0 * lam * Q_A[0]
    rhs[-1] += 2.0 * lam * Q_A[-1]

    q_new = solve(rhs)
    Q_A[1:-1] = q_new

    return Q_A


# SIMPLE INTERFACE RESIDUAL CHECK (OPTIONAL OUTPUT)

def compute_final_interface_residuals(A_L, Q_L, A_A, Q_A, A_R, Q_R, params):
    """Residuals of the chosen interface conditions for the final state."""
    dz = params["dz"]

    qz_left = one_sided_qz_left(Q_A[0], Q_A[1], Q_A[2], dz)
    qz_right = one_sided_qz_right(Q_A[-3], Q_A[-2], Q_A[-1], dz)

    p_left_h = params["alpha_h"] * A_L[-1]
    p_left_a = params["alpha_a"] * A_A[0] - params["beta_a"] * qz_left

    p_right_a = params["alpha_a"] * A_A[-1] - params["beta_a"] * qz_right
    p_right_h = params["alpha_h"] * A_R[0]

    return {
        "left_flow_jump": float(Q_L[-1] - Q_A[0]),
        "right_flow_jump": float(Q_A[-1] - Q_R[0]),
        "left_pressure_jump": float(p_left_h - p_left_a),
        "right_pressure_jump": float(p_right_a - p_right_h),
        "left_area_jump": float(A_L[-1] - A_A[0]),
        "right_area_jump": float(A_A[-1] - A_R[0]),
    }


# MAIN SIMULATION

def run_simulation_fd(
    *,
    params=None,
    use_table_dt=True,
    CFL=0.45,
    snap_every=1000,
):
    """
    Run the Equation (11) finite-difference solver.
    """
    if params is None:
        params = physical_parameters_fd()

    zL, zA, zR = segment_grids(params)

    cmax = max(params["c_h"], params["c_a"])
    dt_cfl = CFL * params["dz"] / cmax
    dt = min(params["dt"], dt_cfl) if use_table_dt else dt_cfl

    Nt = int(np.ceil(params["T_FINAL"] / dt))
    dt = params["T_FINAL"] / Nt

    def pressure_func(t):
        return gaussian_pressure_pulse(
            t,
            P0=params["P0"],
            t0=params["t0"],
            sigma_t=params["sigma_t"],
        )

    exp_h = np.exp(-params["gamma_h"] * dt)
    exp_a = np.exp(-params["gamma_a"] * dt)

    diffusion_data = build_diffusion_solver_aneurysm_interior(
        num_nodes=len(zA),
        D=params["D_a"],
        dt=dt,
        dz=params["dz"],
    )

    # Segment states
    A_L = np.zeros_like(zL)
    Q_L = np.zeros_like(zL)

    A_A = np.zeros_like(zA)
    Q_A = np.zeros_like(zA)

    A_R = np.zeros_like(zR)
    Q_R = np.zeros_like(zR)

    # Initial reconstruction
    interface_info = apply_boundary_states(
        A_L, Q_L, A_A, Q_A, A_R, Q_R, params, 0.0, pressure_func
    )

    result = {
        "times": [0.0],
        "A_L_snap": [A_L.copy()],
        "Q_L_snap": [Q_L.copy()],
        "A_A_snap": [A_A.copy()],
        "Q_A_snap": [Q_A.copy()],
        "A_R_snap": [A_R.copy()],
        "Q_R_snap": [Q_R.copy()],
        "p_in_hist": [pressure_func(0.0)],
        "left_if_hist": [interface_info["left"]],
        "right_if_hist": [interface_info["right"]],
        "zL": zL,
        "zA": zA,
        "zR": zR,
        "params": params,
        "dt_cfl": dt_cfl,
        "dt": dt,
        "Nt": Nt,
    }

    t = 0.0
    for n in range(1, Nt + 1):
        # 0) reconstruct boundaries + interfaces at time t
        apply_boundary_states(A_L, Q_L, A_A, Q_A, A_R, Q_R, params, t, pressure_func)

        # 1) hyperbolic update on each segment
        A_L, Q_L = lax_wendroff_halfstep_segment(
            A_L, Q_L, params["c2_h"], dt, params["dz"]
        )
        A_A, Q_A = lax_wendroff_halfstep_segment(
            A_A, Q_A, params["c2_a"], dt, params["dz"]
        )
        A_R, Q_R = lax_wendroff_halfstep_segment(
            A_R, Q_R, params["c2_h"], dt, params["dz"]
        )

        # 2) rebuild interfaces after hyperbolic step
        apply_boundary_states(
            A_L, Q_L, A_A, Q_A, A_R, Q_R, params, t + dt, pressure_func
        )

        # 3) exact damping on interior Q nodes
        Q_L[1:-1] *= exp_h
        Q_A[1:-1] *= exp_a
        Q_R[1:-1] *= exp_h

        # 4) rebuild interfaces after damping
        apply_boundary_states(
            A_L, Q_L, A_A, Q_A, A_R, Q_R, params, t + dt, pressure_func
        )

        # 5) CN diffusion in aneurysm interior only
        Q_A = diffusion_step_aneurysm_interior(Q_A, diffusion_data)

        # 6) final reconstruction so end-of-step state satisfies interface laws
        interface_info = apply_boundary_states(
            A_L, Q_L, A_A, Q_A, A_R, Q_R, params, t + dt, pressure_func
        )

        t = n * dt

        if (n % snap_every == 0) or (n == Nt):
            result["times"].append(t)
            result["A_L_snap"].append(A_L.copy())
            result["Q_L_snap"].append(Q_L.copy())
            result["A_A_snap"].append(A_A.copy())
            result["Q_A_snap"].append(Q_A.copy())
            result["A_R_snap"].append(A_R.copy())
            result["Q_R_snap"].append(Q_R.copy())
            result["p_in_hist"].append(pressure_func(t))
            result["left_if_hist"].append(interface_info["left"])
            result["right_if_hist"].append(interface_info["right"])

    result["times"] = np.array(result["times"])
    result["p_in_hist"] = np.array(result["p_in_hist"])

    result["final_interface_residuals"] = compute_final_interface_residuals(
        A_L, Q_L, A_A, Q_A, A_R, Q_R, params
    )

    return result


# REPORTING

def print_parameter_summary(result):
    p = result["params"]

    print("=" * 92)
    print("EQUATION (11) FINITE-DIFFERENCE SOLVER WITH EXPLICIT INTERFACE PHYSICS")
    print("=" * 92)
    print(f"L                     = {p['L']:.6f} m")
    print(f"dz                    = {p['dz']:.6e} m")
    print(f"N intervals           = {p['N']}")
    print(f"T_FINAL               = {p['T_FINAL']:.6f} s")
    print(f"dt input              = {p['dt']:.6e} s")
    print(f"dt used               = {result['dt']:.6e} s")
    print(f"dt CFL                = {result['dt_cfl']:.6e} s")
    print(f"Nt                    = {result['Nt']}")
    print("-")
    print(f"Healthy diameter      = {p['Dref_h_mm']:.3f} mm")
    print(f"Aneurysm diameter     = {p['Dref_a_mm']:.3f} mm")
    print(f"za1 requested         = {p['za1_requested']:.6f} m")
    print(f"za2 requested         = {p['za2_requested']:.6f} m")
    print(f"za1 used (node)       = {p['za1']:.6f} m")
    print(f"za2 used (node)       = {p['za2']:.6f} m")
    print(f"left interface index  = {p['iL']}")
    print(f"right interface index = {p['iR']}")
    print("-")
    print(f"alpha_h               = {p['alpha_h']:.6e}")
    print(f"alpha_a               = {p['alpha_a']:.6e}")
    print(f"beta_a                = {p['beta_a']:.6e}")
    print(f"c_h                   = {p['c_h']:.6f} m/s")
    print(f"c_a                   = {p['c_a']:.6f} m/s")
    print(f"D_a                   = {p['D_a']:.6e} m^2/s")
    print(f"gamma_h               = {p['gamma_h']:.6e} 1/s")
    print(f"gamma_a               = {p['gamma_a']:.6e} 1/s")
    print("=" * 92)


def print_interface_statement():
    print("\n" + "=" * 92)
    print("INTERFACE CONDITIONS USED IN THIS EQUATION (11) FDM SOLVER")
    print("=" * 92)
    print("At z = za1 and z = za2:")
    print("  1) continuity of flow:")
    print("         Q^- = Q^+ = q*")
    print("")
    print("  2) continuity of full linearized pressure:")
    print("         p'^- = p'^+")
    print("")
    print("     healthy side:")
    print("         p' = alpha_h A'")
    print("")
    print("     aneurysm side:")
    print("         p' = alpha_a A' + beta_a A_t'")
    print("            = alpha_a A' - beta_a Q_z'")
    print("")
    print("  3) continuity of area A' is NOT imposed.")
    print("")
    print("Important modeling statement:")
    print("  No separate diffusive-flux continuity condition is imposed")
    print("  at the interface in this split FDM solver.")
    print("  Interface flow continuity and full linearized pressure")
    print("  continuity are used as the transmission laws.")
    print("  The aneurysm diffusion substep uses interface flow values")
    print("  as Dirichlet boundary data for the aneurysm interior.")
    print("=" * 92)


def print_implementation_statement():
    print("\n" + "=" * 92)
    print("HOW THE INTERFACE CONDITIONS ARE IMPLEMENTED NUMERICALLY")
    print("=" * 92)
    print("1) The domain is split into three overlapping nodal segments:")
    print("      left healthy, aneurysm, right healthy")
    print("")
    print("2) Interface nodes are duplicated so that area continuity")
    print("   is not artificially forced.")
    print("")
    print("3) At each interface, unknown interface states are obtained from:")
    print("      - characteristic compatibility from adjacent interiors")
    print("      - continuity of common interface flow")
    print("      - continuity of full linearized pressure")
    print("")
    print("4) Q_z on the aneurysm side is approximated by second-order")
    print("   one-sided finite differences.")
    print("")
    print("5) During the diffusion substep, only the aneurysm interior")
    print("   is solved with Crank-Nicolson.")
    print("   The interface flow values are held fixed and used as")
    print("   Dirichlet boundary data.")
    print("")
    print("6) Boundary/interface reconstruction is repeated after")
    print("   hyperbolic, damping, and diffusion substeps so the final")
    print("   end-of-step state satisfies the chosen transmission laws.")
    print("=" * 92)


def print_final_interface_residuals(result):
    r = result["final_interface_residuals"]

    print("\n" + "=" * 80)
    print("FINAL INTERFACE CHECK")
    print("=" * 80)
    print("This check shows whether flow and pressure match at the two interfaces")
    print("at the end of the simulation.")
    print("")
    print(f"Left interface flow difference      = {r['left_flow_jump']:.6e}")
    print(f"Right interface flow difference     = {r['right_flow_jump']:.6e}")
    print(f"Left interface pressure difference  = {r['left_pressure_jump']:.6e}")
    print(f"Right interface pressure difference = {r['right_pressure_jump']:.6e}")
    print("")
    print("Area difference is also shown below.")
    print("This is expected because area continuity is not imposed in this model.")
    print(f"Left interface area difference      = {r['left_area_jump']:.6e}")
    print(f"Right interface area difference     = {r['right_area_jump']:.6e}")
    print("=" * 80)


# VISUALIZATION

def aneurysm_pressure(A_A, Q_A, params):
    """
    Full linearized aneurysm pressure:
        p' = alpha_a A' - beta_a Q_z'
    """
    qz = central_qz(Q_A, params["dz"])
    return params["alpha_a"] * A_A - params["beta_a"] * qz


def visualize_solution(result):
    """
    Global visualization on saved snapshots.
    Separate segments are plotted to avoid forcing artificial
    area continuity at interfaces.
    """
    zL = result["zL"]
    zA = result["zA"]
    zR = result["zR"]
    tgrid = result["times"]
    p = result["params"]

    A_L_snap = result["A_L_snap"]
    Q_L_snap = result["Q_L_snap"]
    A_A_snap = result["A_A_snap"]
    Q_A_snap = result["Q_A_snap"]
    A_R_snap = result["A_R_snap"]
    Q_R_snap = result["Q_R_snap"]
    p_in_hist = result["p_in_hist"]

    def pressure_fields(i):
        pL = p["alpha_h"] * A_L_snap[i]
        pA = aneurysm_pressure(A_A_snap[i], Q_A_snap[i], p)
        pR = p["alpha_h"] * A_R_snap[i]
        return pL, pA, pR

    def global_minmax(arr_groups):
        vmin = min(np.min(a) for group in arr_groups for a in group)
        vmax = max(np.max(a) for group in arr_groups for a in group)
        if abs(vmax - vmin) < 1.0e-15:
            vmin -= 1.0
            vmax += 1.0
        return 1.05 * vmin, 1.05 * vmax

    A_ymin, A_ymax = global_minmax([A_L_snap, A_A_snap, A_R_snap])
    Q_ymin, Q_ymax = global_minmax([Q_L_snap, Q_A_snap, Q_R_snap])

    pL_all = [p["alpha_h"] * a for a in A_L_snap]
    pA_all = [aneurysm_pressure(a, q, p) for a, q in zip(A_A_snap, Q_A_snap)]
    pR_all = [p["alpha_h"] * a for a in A_R_snap]
    P_ymin, P_ymax = global_minmax([pL_all, pA_all, pR_all])

    fig = plt.figure(figsize=(13, 10))

    # Area
    ax1 = plt.axes([0.08, 0.72, 0.86, 0.18])
    line_AL, = ax1.plot(zL, A_L_snap[0], lw=2.0, label="A left")
    line_AA, = ax1.plot(zA, A_A_snap[0], lw=2.0, label="A aneurysm")
    line_AR, = ax1.plot(zR, A_R_snap[0], lw=2.0, label="A right")
    ax1.axvline(p["za1"], linestyle="--", lw=1.0)
    ax1.axvline(p["za2"], linestyle="--", lw=1.0)
    ax1.set_ylabel("A' [m²]")
    ax1.set_title("Wave–Diffusion Solver with Healthy–Aneurysm Interface Conditions")
    ax1.set_ylim(A_ymin, A_ymax)
    ax1.grid(True, alpha=0.35)
    ax1.legend(loc="upper right")

    # Flow
    ax2 = plt.axes([0.08, 0.49, 0.86, 0.18])
    line_QL, = ax2.plot(zL, Q_L_snap[0], lw=2.0, label="Q left")
    line_QA, = ax2.plot(zA, Q_A_snap[0], lw=2.0, label="Q aneurysm")
    line_QR, = ax2.plot(zR, Q_R_snap[0], lw=2.0, label="Q right")
    ax2.axvline(p["za1"], linestyle="--", lw=1.0)
    ax2.axvline(p["za2"], linestyle="--", lw=1.0)
    ax2.set_ylabel("Q' [m³/s]")
    ax2.set_ylim(Q_ymin, Q_ymax)
    ax2.grid(True, alpha=0.35)
    ax2.legend(loc="upper right")

    # Pressure
    ax3 = plt.axes([0.08, 0.26, 0.86, 0.18])
    pL0, pA0, pR0 = pressure_fields(0)
    line_pL, = ax3.plot(zL, pL0, lw=2.0, label="p left")
    line_pA, = ax3.plot(zA, pA0, lw=2.0, label="p aneurysm")
    line_pR, = ax3.plot(zR, pR0, lw=2.0, label="p right")
    ax3.axvline(p["za1"], linestyle="--", lw=1.0)
    ax3.axvline(p["za2"], linestyle="--", lw=1.0)
    ax3.set_xlabel("Axial position z [m]")
    ax3.set_ylabel("p' [Pa]")
    ax3.set_ylim(P_ymin, P_ymax)
    ax3.grid(True, alpha=0.35)
    ax3.legend(loc="upper right")

    # Inlet pulse
    ax4 = plt.axes([0.08, 0.10, 0.40, 0.08])
    ax4.plot(tgrid, p_in_hist, lw=2.0)
    time_marker = ax4.axvline(tgrid[0], linestyle="--", lw=1.5)
    ax4.set_xlim(tgrid[0], tgrid[-1])
    pin_max = max(np.max(np.abs(p_in_hist)), 1.0e-12)
    ax4.set_ylim(-0.1 * pin_max, 1.15 * pin_max)
    ax4.set_title("Inlet pressure pulse")
    ax4.set_xlabel("Time [s]")
    ax4.set_ylabel("p_in [Pa]")
    ax4.grid(True, alpha=0.3)

    # Time slider
    ax_time = plt.axes([0.15, 0.02, 0.70, 0.03])
    slider = Slider(ax_time, "Time [s]", tgrid[0], tgrid[-1], valinit=tgrid[0])

    def update(val):
        i = np.argmin(np.abs(tgrid - val))

        line_AL.set_ydata(A_L_snap[i])
        line_AA.set_ydata(A_A_snap[i])
        line_AR.set_ydata(A_R_snap[i])

        line_QL.set_ydata(Q_L_snap[i])
        line_QA.set_ydata(Q_A_snap[i])
        line_QR.set_ydata(Q_R_snap[i])

        pLi, pAi, pRi = pressure_fields(i)
        line_pL.set_ydata(pLi)
        line_pA.set_ydata(pAi)
        line_pR.set_ydata(pRi)

        time_marker.set_xdata([tgrid[i], tgrid[i]])
        fig.canvas.draw_idle()

    slider.on_changed(update)
    plt.show()


# MAIN

if __name__ == "__main__":
    params = physical_parameters_fd(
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

    result = run_simulation_fd(
        params=params,
        use_table_dt=True,
        CFL=0.45,
        snap_every=1000,
    )

    print_parameter_summary(result)
    print_interface_statement()
    print_implementation_statement()
    print_final_interface_residuals(result)

    visualize_solution(result)
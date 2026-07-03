import numpy as np

def apply_inlet_bc(A, Q, c):
    """
    Characteristic-based inlet boundary condition.

    Uses the nearest interior node to set the left boundary.
    This is intended to reduce artificial wave reflection.
    """
    Wm = Q[1] - c * A[1]
    A[0] = -Wm / (2.0 * c)
    Q[0] = Wm / 2.0
    return A, Q


def apply_outlet_bc(A, Q, c):
    """
    Characteristic-based outlet boundary condition.

    Uses the nearest interior node to set the right boundary.
    This is intended to reduce artificial wave reflection.
    """
    Wp = Q[-2] + c * A[-2]
    A[-1] = Wp / (2.0 * c)
    Q[-1] = Wp / 2.0
    return A, Q

def run_lax_wendroff_test(
    *,
    c=1.0,
    delta=1.0 / 5.0,
    L=1.0,
    N=300,
    T_FINAL=5.0,
    dt=5.0e-4,
    snap_every=10,
):
    """
    Run the damped linear wave test model using Lax-Wendroff.

    PDE system:
        A_t + Q_z = 0
        Q_t + c^2 A_z = -delta Q

    Returns:
        dict with z, times, A_snap, Q_snap, dz, dt, CFL
    """
    if N < 3:
        raise ValueError("N must be at least 3.")

    dz = L / (N - 1)
    z = np.linspace(0.0, L, N)

    Nt = int(T_FINAL / dt) + 1
    CFL = c * dt / dz

    sigma = 4.0 * dz
    A = np.exp(-((z - 0.7 * L) ** 2) / sigma**2)
    Q = np.exp(-((z - 0.4 * L) ** 2) / sigma**2)

    return {
        "z": z,
        "A_initial": A,
        "Q_initial": Q,
        "dz": dz,
        "dt": dt,
        "Nt": Nt,
        "CFL": CFL,
    }
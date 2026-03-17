import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider

# ----------------------------
# PDE: DAMPED LINEAR WAVE SYSTEM
#   Q_t + c^2 A_z + delta Q = 0
#   A_t + Q_z = 0
# ----------------------------

def apply_bc(A, Q, c, bc_type="characteristic"):

    if bc_type == "periodic":
        A[0]  = A[-2]
        A[-1] = A[1]
        Q[0]  = Q[-2]
        Q[-1] = Q[1]
        return A, Q

    if bc_type == "neumann":
        A[0]  = A[1]
        A[-1] = A[-2]
        Q[0]  = Q[1]
        Q[-1] = Q[-2]
        return A, Q

    if bc_type == "mixed":
        Q[0] = Q[1] + A[1] - A[0]
        A[0] = A[1] + Q[1] - Q[0]

        Q[-1] = Q[-2] + A[-2] - A[-1]
        A[-1] = A[-2] + Q[-2] - Q[-1]
        return A, Q

    if bc_type == "characteristic":

        Wp_in = Q[1] + c*A[1]
        Wm_out = Q[1] - c*A[1]

        Q[0] = 0.5*(Wp_in + Wm_out)
        A[0] = (Wp_in - Wm_out)/(2*c)

        Wm_in = Q[-2] - c*A[-2]
        Wp_out = Q[-2] + c*A[-2]

        Q[-1] = 0.5*(Wp_out + Wm_in)
        A[-1] = (Wp_out - Wm_in)/(2*c)

        return A, Q


def lax_wendroff_step(A, Q, c, delta, dz, dt, bc_type):

    N = len(A)

    A, Q = apply_bc(A, Q, c, bc_type)

    A_half = np.zeros(N-1)
    Q_half = np.zeros(N-1)

    for i in range(N-1):

        A_half[i] = 0.5*(A[i]+A[i+1]) - 0.5*dt*(Q[i+1]-Q[i])/dz

        Q_half[i] = 0.5*(Q[i]+Q[i+1]) - 0.5*dt*(
            c**2*(A[i+1]-A[i])/dz + delta*0.5*(Q[i]+Q[i+1])
        )

    A_new = A.copy()
    Q_new = Q.copy()

    for i in range(1, N-1):

        A_new[i] = A[i] - dt*(Q_half[i]-Q_half[i-1])/dz

        Q_new[i] = Q[i] - dt*(
            c**2*(A_half[i]-A_half[i-1])/dz +
            delta*0.5*(Q_half[i]+Q_half[i-1])
        )

    A_new, Q_new = apply_bc(A_new, Q_new, c, bc_type)

    return A_new, Q_new


def run_simulation(c=1.0,delta=0.0,L=1.0,N=300,T_FINAL=5.0,CFL=1,bc_type="mixed",snap_every=10):

    dz = L/(N-1)
    z = np.linspace(0,L,N)

    dt = CFL*dz/c
    Nt = int(T_FINAL/dt)+1

    sigma = 4*dz

    A = np.exp(-((z-0.7)**2)/sigma**2)
    Q = np.exp(-((z-0.4)**2)/sigma**2)

    A_snap=[A.copy()]
    Q_snap=[Q.copy()]
    times=[0]

    for n in range(1,Nt):

        A,Q = lax_wendroff_step(A,Q,c,delta,dz,dt,bc_type)

        if n % snap_every == 0:

            A_snap.append(A.copy())
            Q_snap.append(Q.copy())
            times.append(n*dt)

    return z,np.array(times),np.array(A_snap),np.array(Q_snap)


# ----------------------------
# Visualization
# ----------------------------

if __name__ == "__main__":

    z,times,A_snap,Q_snap = run_simulation(bc_type="periodic")

    fig = plt.figure(figsize=(10,6))

    # ---------------- MAIN GRAPH ----------------
    ax = plt.axes([0.1,0.55,0.85,0.35])

    line_A, = ax.plot(z,A_snap[0],lw=2,label="Area A (m²)")
    line_Q, = ax.plot(z,Q_snap[0],lw=2,label="Flow Q (m³/s)")

    ax.set_xlabel("Axial Position z (m)")
    ax.set_ylabel("Physical Quantity (SI Units)")
    ax.set_title("Blood Flow Wave Propagation in Artery")

    ax.grid()
    ax.legend()

    ax.set_ylim(
        1.1*min(np.min(A_snap),np.min(Q_snap)),
        1.1*max(np.max(A_snap),np.max(Q_snap))
    )


    # ---------------- TUBE VIEW ----------------
    ax_tube = plt.axes([0.1,0.25,0.85,0.18])

    base_radius = 0.005
    scale = 0.003

    r = base_radius + scale*A_snap[0]

    tube_top, = ax_tube.plot(z, r, color="navy", lw=3)
    tube_bottom, = ax_tube.plot(z, -r, color="navy", lw=3)

    ax_tube.set_xlim(z[0],z[-1])
    ax_tube.set_ylim(-0.015,0.015)

    ax_tube.set_title("Artery Cross Section Deformation (m)",pad=15)
    ax_tube.set_ylabel("Radius (m)")

    ax_tube.grid(True,alpha=0.3)


    # ---------------- SLIDER ----------------
    ax_time = plt.axes([0.15,0.05,0.7,0.04])

    slider = Slider(ax_time,"Time (s)",times[0],times[-1],valinit=times[0])


    def update(val):

        idx = np.argmin(np.abs(times-val))

        line_A.set_ydata(A_snap[idx])
        line_Q.set_ydata(Q_snap[idx])

        A = A_snap[idx]

        r = base_radius + scale*A

        tube_top.set_ydata(r)
        tube_bottom.set_ydata(-r)

        fig.canvas.draw_idle()


    slider.on_changed(update)

    plt.show()
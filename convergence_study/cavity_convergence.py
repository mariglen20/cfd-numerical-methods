import os
import sys
import numpy as np
import matplotlib.pyplot as plt

# The lid-driven cavity solver modules are reused as they are
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "cavity_flow"))
import grid
import boundary as bnd
import initial as init
import poisson as pssn
import projection as proj
import operators as ops
import validation as val

# Convergence study of the lid-driven cavity solver (Chorin projection, Re = 100).
# There is no exact solution, so the observed order is computed from three solutions
# on grids refined by a factor 2 (h, h/2, h/4), compared on the nodes they share:
#     p = log( ||f_h - f_h/2|| / ||f_h/2 - f_h/4|| ) / log(2)
#
# Test 1: mesh refinement at steady state, N = 17, 33, 65, 129 nodes per side.
#         The steady solution does not depend on dt (at steady state u* - dt grad(p) = u
#         gives -conv(u) + lap(u)/Re - grad(p) = 0 and div(u) = 0), so this isolates the space error.
# Test 2: time-step refinement on a fixed 33 x 33 grid, solution compared at t = 1
#         (transient, impulsively started lid) with a constant dt halved 5 times.
#         Explicit Euler + first-order splitting: expected order 1.

RE = 100.0


def step(u, v, dt, g, poisson):
    """One step of the projection method, the same sequence as cavity_flow/main.py."""
    u_star, v_star = proj.u_intermediate(u, v, dt, RE, g)
    u_star, v_star = bnd.apply_bc_velocity(u_star, v_star)
    p = poisson.solve(ops.divergence_forward(u_star, v_star, g) / dt)
    u_new, v_new = proj.project(u_star, v_star, p, dt, g)
    return bnd.apply_bc_velocity(u_new, v_new)


def solve_steady(N, tol=1e-6, max_steps=500000):
    """
    Marches in time to steady state. The stopping test is on the time derivative
    max|u^(n+1) - u^n| / dt, so the same tolerance means the same accuracy on every grid
    (dt shrinks with the grid, so a test on max|u^(n+1) - u^n| alone would stop finer grids earlier).
    """
    g = grid.Grid(N, N, 1, 1)
    poisson = pssn.PoissonSolver(g)
    u, v, _ = init.apply_initial_conditions(g)
    u, v = bnd.apply_bc_velocity(u, v)

    for n in range(max_steps):
        dt = proj.compute_dt(u, v, g, RE, 0.5)
        u_new, v_new = step(u, v, dt, g, poisson)
        res = max(np.max(np.abs(u_new - u)), np.max(np.abs(v_new - v))) / dt
        u, v = u_new, v_new
        if res < tol:
            break

    print(f"N = {N:4d}: steady state after {n} steps, max|du/dt| = {res:.1e}")
    return g, u, v


def solve_until(N, dt, T):
    """Constant time step from rest up to t = T."""
    g = grid.Grid(N, N, 1, 1)
    poisson = pssn.PoissonSolver(g)
    u, v, _ = init.apply_initial_conditions(g)
    u, v = bnd.apply_bc_velocity(u, v)

    for _ in range(int(round(T / dt))):
        u, v = step(u, v, dt, g, poisson)
    return u, v


def rms(e):
    return np.sqrt(np.mean(e**2))


def restrict(f, N, Nc):
    """Values of f (N x N) on the nodes of the coarser Nc x Nc grid (grids are nested, N - 1 = 2^k)."""
    s = (N - 1) // (Nc - 1)
    return f[::s, ::s]


def three_grid_order(d):
    """Observed order from the differences between successive grids (refinement ratio 2)."""
    d = np.asarray(d)
    return np.log(d[:-1] / d[1:]) / np.log(2)


# ---------------- Test 1: mesh refinement ----------------

def mesh_study(Ns=(17, 33, 65, 129)):
    sols = [solve_steady(N) for N in Ns]
    Nc = Ns[0]

    # differences between successive grids on the common (coarsest) nodes, RMS over the whole field
    du, dv = [], []
    for (g1, u1, v1), (g2, u2, v2) in zip(sols[:-1], sols[1:]):
        du.append(rms(restrict(u1, g1.Nx, Nc) - restrict(u2, g2.Nx, Nc)))
        dv.append(rms(restrict(v1, g1.Nx, Nc) - restrict(v2, g2.Nx, Nc)))

    # a point value: u at the cavity centre (0.5, 0.5), a node of every grid
    uc = np.array([u[(g.Ny - 1) // 2, (g.Nx - 1) // 2] for g, u, v in sols])

    # error against Ghia et al. (1982) on the centerlines
    ghia = [val.compute_errors(*val.get_profiles(u, v, g)) for g, u, v in sols]

    h = [g.dx for g, u, v in sols]
    print("\nMesh refinement (steady state, Re = 100)")
    print("   N       h      u(0.5,0.5)   Ghia RMS u   Ghia RMS v")
    for N, hi, c, e in zip(Ns, h, uc, ghia):
        print(f"{N:4d}  {hi:.5f}   {c:.5f}     {e['u_rms']:.2e}     {e['v_rms']:.2e}")
    print("RMS of u differences between grids:", np.array2string(np.array(du), precision=2))
    print("RMS of v differences between grids:", np.array2string(np.array(dv), precision=2))
    print("observed order, u field     :", np.round(three_grid_order(du), 2))
    print("observed order, v field     :", np.round(three_grid_order(dv), 2))
    p_c = three_grid_order(np.abs(np.diff(uc)))
    print("observed order, u(0.5,0.5)  :", np.round(p_c, 2))

    # Richardson extrapolation and grid convergence index (Roache, Fs = 1.25) on the three finest grids
    p = p_c[-1]
    r = 2.0
    u_ext = uc[-1] + (uc[-1] - uc[-2]) / (r**p - 1)
    gci = 1.25 * abs((uc[-1] - uc[-2]) / uc[-1]) / (r**p - 1)
    print(f"Richardson extrapolation u(0.5,0.5) = {u_ext:.4f}, GCI on the finest grid = {100 * gci:.1f} %")

    return h, du, dv, ghia


# ---------------- Test 2: time-step refinement ----------------

def time_study(N=33, T=1.0, dt0=0.008, levels=6):
    dts = [dt0 / 2**k for k in range(levels)]
    sols = [solve_until(N, dt, T) for dt in dts]

    d = [max(np.max(np.abs(sols[k][0] - sols[k + 1][0])), np.max(np.abs(sols[k][1] - sols[k + 1][1])))
         for k in range(levels - 1)]

    print(f"\nTime-step refinement ({N} x {N} grid, t = {T})")
    for dt, dk in zip(dts[:-1], d):
        print(f"dt = {dt:.5f}   max|u_dt - u_dt/2| = {dk:.3e}")
    print("observed order in time:", np.round(three_grid_order(d), 2))

    return dts[:-1], d


if __name__ == "__main__":

    h, du, dv, ghia = mesh_study()
    dts, d = time_study()

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

    h = np.array(h)
    hm = h[:-1]     # difference between grid h and h/2 plotted at h
    axes[0].loglog(hm, du, 'o-', label=r'$\|u_h - u_{h/2}\|_{RMS}$')
    axes[0].loglog(hm, dv, 's-', label=r'$\|v_h - v_{h/2}\|_{RMS}$')
    axes[0].loglog(h, [e['u_rms'] for e in ghia], '^--', label='RMS error vs Ghia, u(0.5, y)')
    axes[0].loglog(hm, du[0] * (hm / hm[0]), 'k:', label='order 1')
    axes[0].loglog(hm, du[0] * (hm / hm[0])**2, 'k--', alpha=0.5, label='order 2')
    axes[0].set_xlabel('h'); axes[0].set_title('Cavity, mesh refinement (Re = 100)')
    axes[0].legend(fontsize=8); axes[0].grid(alpha=0.3, which='both')

    dts = np.array(dts)
    axes[1].loglog(dts, d, 'o-', label=r'$\max|u_{\Delta t} - u_{\Delta t/2}|$')
    axes[1].loglog(dts, d[0] * (dts / dts[0]), 'k:', label='order 1')
    axes[1].xaxis.set_minor_formatter(plt.NullFormatter())
    axes[1].xaxis.set_minor_formatter(plt.NullFormatter())
    axes[1].set_xlabel(r'$\Delta t$'); axes[1].set_title('Cavity, time-step refinement (33 x 33, t = 1)')
    axes[1].legend(fontsize=8); axes[1].grid(alpha=0.3, which='both')

    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(os.path.abspath(__file__)), "cavity_convergence.png"), dpi=120)
    plt.show()

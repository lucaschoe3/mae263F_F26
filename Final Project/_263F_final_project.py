"""
2D soft pneumatic fish-tail actuator: implicit simulation (Algorithm 1) and
GA gait matching / pressure tuning (Algorithm 2) from the project proposal.

Built on beam_with_hydrodynamics.py (implicit Euler + Newton, fixed base nodes,
quadratic drag). Differences from that file:
  * Elastic forces come from the appendix gradEb/hessEb/gradEs/hessEs (looked up next to
    this script, in ./appendix, or in ../../appendix). hessEb.py needs crossMat.py in the
    same folder and a "from crossMat import crossMat" line at its top (both provided).
  * Pressure chambers: one rectangular chamber on each side of a central wall. Each
    chamber's gauge pressure gives a bending moment M = (P - Pext) * A_c * e about the
    spine (A_c = chamber cross-section, e = chamber centroid to spine axis), and the net
    moment (left minus right) drives the rod as a natural curvature kappa0 = M / EI over the
    chamber span. EI, EA and the mass come from the hollow cross-section. (Old note: the
    actuation used to be kappa0 = c * dP, uniform on all
    interior nodes).
  * Records tip path, shapes and the base reaction force/moment.

Usage: edit the USER SETTINGS block and just press Run, or use flags (they override it):
  python actuator_sim.py sim [--dP0 8000 --freq 2.0 --Pext 0]
  python actuator_sim.py ga  [--pop 16 --gens 8]
Add --noshow to only save figures.
"""

import argparse
import os
import sys
import numpy as np
import matplotlib.pyplot as plt

_here = os.path.dirname(os.path.abspath(__file__))
for _d in (_here, os.path.join(_here, 'appendix'), os.path.join(_here, '..', '..', 'appendix')):
    sys.path.append(_d)

from gradEb import gradEb
from hessEb import hessEb              # hessEb.py imports crossMat from crossMat.py
from gradEs import gradEs
from hessEs import hessEs


# ---------------------------------------------------------------------------
# Parameters (SI units). Ecoflex 00-50 plate in water, 2D (per-width via w, t).
# ---------------------------------------------------------------------------
# ===========================================================================
# USER SETTINGS: edit these, then press Start / Run. Command-line flags (if given) override
# the run settings at the bottom; the material/geometry/solver values are edited here.
# ===========================================================================

# --- What to run when started with no arguments -----------------------------
RUN_MODE = 'sim'          # 'sim' = Algorithm 1 only, 'ga' = Algorithm 2 (GA gait matching, slow)
DP0 = 50e3                # sim: pressure-difference amplitude dP0 [Pa] (one chamber at a time)
FREQ = 2.0                # sim: actuation frequency [Hz]
PEXT = 0.0                # external (ambient) pressure [Pa]
GA_POP = 16               # ga: population size
GA_GENS = 8               # ga: max generations
SHOW_PLOTS = True         # open plot windows (figures are always saved as PNGs)

# --- Geometry ----------------------------------------------------------------
L = 0.10                  # spine length [m]
N = 50                    # number of nodes
W = 0.03                  # out-of-plane width of the tail [m]
# Cross-section (in the bending plane), from the centerline outward on each side:
#   central wall (WALL) | chamber (CH_H) | outer wall (WALL)   -> total H = 3*WALL + 2*CH_H
CH_H = 0.025              # chamber height, transverse to the spine [m]
CH_L = 0.10               # chamber length along the spine, from the base [m] (0.1 = whole tail)
WALL = 0.02               # wall thickness (central and outer walls) [m]

# --- Material (Ecoflex 00-50) ------------------------------------------------
YOUNGS = 83e3             # Young's modulus [Pa]
RHO_SOLID = 1070.0        # solid density [kg/m^3]

# --- Actuation ---------------------------------------------------------------
GA_DP_RANGE = (5e3, 1.5e5)  # ga: search range of dP0 [Pa]

# --- Fluid -------------------------------------------------------------------
RHO_FLUID = 1000.0        # water density at Pext = 0 [kg/m^3]
K_FLUID = 2.2e9           # water bulk modulus [Pa] (Pext changes density slightly)
CD = 1.1                  # quadratic drag coefficient

# --- Time stepping / Newton solver -------------------------------------------
DT = 0.005                # time step [s]
T_TOTAL = 2.0             # total simulated time [s]
QTOL_SCALE = 1e-3         # Newton tolerance = (L/N) * QTOL_SCALE [m]
MAX_ITER = 20             # max Newton iterations per step


def default_params():
    """Collect the settings above into the parameter dict used by the solver."""
    H = 3 * WALL + 2 * CH_H                      # total transverse thickness
    e = WALL / 2 + CH_H / 2                      # chamber centroid to spine axis
    A_c = CH_H * W                               # chamber cross-section (pressure area)
    A_mat = W * (H - 2 * CH_H)                   # solid cross-section area (walls only)
    I = W * H**3 / 12 - 2 * (W * CH_H**3 / 12 + W * CH_H * e**2)   # hollow-section 2nd moment
    return dict(
        L=L, N=N, w=W, H=H, e=e, A_c=A_c, chL=CH_L, Y=YOUNGS, rho_s=RHO_SOLID,
        EI=YOUNGS * I, EA=YOUNGS * A_mat, rhoA=RHO_SOLID * A_mat,
        rho_f0=RHO_FLUID, K_f=K_FLUID, Cd=CD,
        dt=DT, T=T_TOTAL, qtol_scale=QTOL_SCALE, maxIter=MAX_ITER,
    )


# ---------------------------------------------------------------------------
# Elastic forces (return F = -dE/dq and J = -d2E/dq2)
# ---------------------------------------------------------------------------
def getFb(q, EI, vlen, kappa0):
    """
    Bending force/Jacobian (appendix gradEb/hessEb, DER curvature). kappa0 [1/m] is the
    natural curvature (scalar or one value per node); the appendix functions want the discrete
    value, kappa0 * voronoi length.
    """
    ndof = q.size
    nv = ndof // 2
    Fb = np.zeros(ndof)
    Jb = np.zeros((ndof, ndof))
    for k in range(1, nv - 1):
        ind = np.arange(2 * k - 2, 2 * k + 4)
        kb0 = (kappa0[k] if np.ndim(kappa0) else kappa0) * vlen[k]
        Fb[ind] -= gradEb(*q[ind], kb0, vlen[k], EI)
        Jb[np.ix_(ind, ind)] -= hessEb(*q[ind], kb0, vlen[k], EI)
    return Fb, Jb


def getFs(q, EA, refLen):
    """Stretching force/Jacobian (appendix gradEs/hessEs)."""
    ndof = q.size
    nv = ndof // 2
    Fs = np.zeros(ndof)
    Js = np.zeros((ndof, ndof))
    for k in range(nv - 1):
        ind = np.arange(2 * k, 2 * k + 4)
        Fs[ind] -= gradEs(*q[ind], refLen[k], EA)
        Js[np.ix_(ind, ind)] -= hessEs(*q[ind], refLen[k], EA)
    return Fs, Js


_I2 = np.eye(2)


# ---------------------------------------------------------------------------
# Hydrodynamics
# ---------------------------------------------------------------------------
def getFh(q, q_old, dt, rho_f, Cd, w, vlen, eps=1e-6):
    """Quadratic drag on every node (still water), smoothed speed so J stays finite."""
    ndof = q.size
    Fh = np.zeros(ndof)
    Jh = np.zeros((ndof, ndof))
    for k in range(ndof // 2):
        ind = slice(2 * k, 2 * k + 2)
        u = (q[ind] - q_old[ind]) / dt
        speed = np.sqrt(u @ u + eps**2)
        cc = 0.5 * rho_f * Cd * w * vlen[k]     # projected area = width * Voronoi length
        Fh[ind] = -cc * speed * u
        Jh[ind, ind] = -cc / dt * (speed * _I2 + np.outer(u, u) / speed)
    return Fh, Jh


# ---------------------------------------------------------------------------
# Algorithm 1: implicit simulation
# ---------------------------------------------------------------------------
def simulate(p, dP_fun, Pext=0.0, record_every=1):
    """
    Advance the actuator with implicit Euler + Newton. dP_fun(t) = P_L(t) - P_R(t) [Pa].
    Pext only enters through the hydrostatic water density rho_f = rho_f0 (1 + Pext/K_f).
    Returns dict with t, tip, shapes, reaction force Rx,Ry, base moment Mz, dP, converged.
    """
    N, L = p['N'], p['L']
    ndof = 2 * N
    q = np.zeros(ndof)
    q[0::2] = np.linspace(0, L, N)

    edge = np.diff(q.reshape(-1, 2), axis=0)
    refLen = np.linalg.norm(edge, axis=1)
    vlen = np.zeros(N)
    vlen[0], vlen[-1] = 0.5 * refLen[0], 0.5 * refLen[-1]
    vlen[1:-1] = 0.5 * (refLen[:-1] + refLen[1:])

    w = p['w']
    EA, EI = p['EA'], p['EI']
    xnode = np.linspace(0, L, N)
    inChamber = xnode <= p['chL'] + 1e-12                # nodes under the chambers
    m = np.zeros(ndof)
    m[:] = np.repeat(p['rhoA'] * vlen, 2)     # lumped node masses
    mMat = np.diag(m)
    rho_f = p['rho_f0'] * (1 + Pext / p['K_f'])

    fixed = np.array([0, 1, 2, 3])                       # first two nodes clamped
    free = np.setdiff1d(np.arange(ndof), fixed)
    dt = p['dt']
    nsteps = int(round(p['T'] / dt))
    qtol = L / N * p['qtol_scale']

    q_old, u_old = q.copy(), np.zeros(ndof)
    t_hist, tip, dPh, PLh, PRh, Rh, Mh, shapes, t_shapes = [], [], [], [], [], [], [], [], []
    ok = True
    for j in range(nsteps):
        tn = (j + 1) * dt
        dP = dP_fun(tn)
        # Chambers: dP > 0 pressurizes the left chamber, dP < 0 the right one (gauge, vs Pext)
        PL = Pext + max(dP, 0.0)
        PR = Pext + max(-dP, 0.0)
        Mnet = ((PL - Pext) - (PR - Pext)) * p['A_c'] * p['e']   # left minus right moment
        kappa0 = np.where(inChamber, Mnet / EI, 0.0)      # natural curvature per node
        qn = q_old.copy()
        err, it = 10 * qtol, 0
        while err > qtol:
            Fb, Jb = getFb(qn, EI, vlen, kappa0)
            Fs, Js = getFs(qn, EA, refLen)
            Fh, Jh = getFh(qn, q_old, dt, rho_f, p['Cd'], w, vlen)
            f = m * (qn - q_old) / dt**2 - m * u_old / dt - (Fb + Fs + Fh)
            J = mMat / dt**2 - (Jb + Js + Jh)
            dq = np.linalg.solve(J[np.ix_(free, free)], f[free])
            qn[free] -= dq
            err = np.linalg.norm(dq)
            it += 1
            if err > qtol and it >= p['maxIter']:
                ok = False
                break
        if not ok:
            break
        # Base reaction = constrained-DOF residual (M a - F_internal/external) at the clamp
        Rfix = f[fixed].reshape(-1, 2)
        R = Rfix.sum(0)
        xfix = qn[fixed].reshape(-1, 2)
        r = xfix - xfix[0]                                # moment about the base node
        Mz = np.sum(r[:, 0] * Rfix[:, 1] - r[:, 1] * Rfix[:, 0])

        u_old = (qn - q_old) / dt
        q_old = qn.copy()
        if j % record_every == 0:
            t_hist.append(tn); tip.append(qn[-2:].copy()); dPh.append(dP); PLh.append(PL); PRh.append(PR)
            Rh.append(R); Mh.append(Mz); shapes.append(qn.copy())
    return dict(t=np.array(t_hist), tip=np.array(tip), dP=np.array(dPh), PL=np.array(PLh), PR=np.array(PRh),
                R=np.array(Rh), Mz=np.array(Mh), shapes=np.array(shapes), ok=ok)


# ---------------------------------------------------------------------------
# Target gait (PLACEHOLDER for Videler & Hess 1984 mackerel data)
# Travelling wave with a quadratic amplitude envelope growing toward the tail.
# Replace target_gait() with the digitized mackerel midline when you have it.
# ---------------------------------------------------------------------------
def target_gait(p, t, f_t=2.0, A_tip_frac=0.15, wavelength_frac=1.0):
    N, L = p['N'], p['L']
    dl = L / (N - 1)
    x = np.linspace(0, L, N)
    amp = A_tip_frac * L * (x / L) ** 2
    lam = wavelength_frac * L
    y = amp[None, :] * np.sin(2 * np.pi * f_t * t[:, None] - 2 * np.pi * x[None, :] / lam)
    y -= y[:, :1]                                         # base node at y = 0
    dx = np.sqrt(np.maximum(dl**2 - np.diff(y, axis=1) ** 2, 0))   # keep arc length
    xs = np.concatenate([np.zeros((t.size, 1)), np.cumsum(dx, axis=1)], axis=1)
    out = np.zeros((t.size, 2 * N))
    out[:, 0::2], out[:, 1::2] = xs, y
    return out


# ---------------------------------------------------------------------------
# Algorithm 2: GA over dP0, omega (and a phase offset) with dP(t) = dP0 sin(omega t + phi)
# ---------------------------------------------------------------------------
def gait_error(params_vec, p, Pext, target_kw, window_frac=0.5):
    dP0, omega, phase = params_vec
    res = simulate(p, lambda t: dP0 * np.sin(omega * t + phase), Pext)
    if not res['ok']:
        return 1e6
    tgt = target_gait(p, res['t'], **target_kw)
    start = int((1 - window_frac) * res['t'].size)        # skip the start-up transient
    diff = res['shapes'][start:] - tgt[start:]
    return np.mean(np.sum(diff**2, axis=1))


def run_ga(p, Pext=0.0, bounds=None,
           Np=16, gens=8, seed=0, target_kw=None, tol=1e-9):
    if bounds is None:
        bounds = (GA_DP_RANGE, (2 * np.pi * 0.5, 2 * np.pi * 4), (-np.pi, np.pi))
    rng = np.random.default_rng(seed)
    target_kw = target_kw or {}
    lo, hi = np.array(bounds).T
    pop = lo + rng.random((Np, 3)) * (hi - lo)
    fit = np.array([gait_error(x, p, Pext, target_kw) for x in pop])
    hist = [fit.min()]
    for g in range(gens):
        order = np.argsort(fit)
        elite = pop[order[:max(2, Np // 4)]]              # selection: keep best quarter
        children = []
        while len(children) < Np - len(elite):
            a, b = elite[rng.integers(len(elite), size=2)]
            alpha = rng.random(3)
            child = alpha * a + (1 - alpha) * b           # crossover (blend)
            child += rng.normal(0, 0.1, 3) * (hi - lo) * (rng.random(3) < 0.4)   # mutation
            children.append(np.clip(child, lo, hi))
        new = np.array(children)
        new_fit = np.array([gait_error(x, p, Pext, target_kw) for x in new])
        pop = np.vstack([elite, new])
        fit = np.concatenate([fit[order[:len(elite)]], new_fit])
        hist.append(fit.min())
        print(f'Gen {g + 1}/{gens}: best E = {fit.min():.3e}  '
              f'(dP0={pop[fit.argmin()][0]:.0f} Pa, f={pop[fit.argmin()][1] / 2 / np.pi:.2f} Hz)')
        if len(hist) > 2 and abs(hist[-2] - hist[-1]) < tol:
            break                                         # E converged
    best = pop[fit.argmin()]
    return best, fit.min(), hist


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------
def plot_results(res, p, title, tgt=None, tag='sim'):
    fig, ax = plt.subplots(2, 2, figsize=(11, 8))
    n = res['shapes'].shape[0]
    for i in np.linspace(0, n - 1, 12).astype(int):
        s = res['shapes'][i]
        ax[0, 0].plot(s[0::2], s[1::2], '-', color=plt.cm.viridis(i / n), lw=1)
    ax[0, 0].plot(res['tip'][:, 0], res['tip'][:, 1], 'r--', lw=0.8, label='tip path')
    if tgt is not None:
        ax[0, 0].plot(tgt[:, -2], tgt[:, -1], 'k:', lw=1, label='target tip path')
    ax[0, 0].set_aspect('equal'); ax[0, 0].set_title('Shapes (viridis = time)')
    ax[0, 0].set_xlabel('x [m]'); ax[0, 0].set_ylabel('y [m]'); ax[0, 0].legend()
    ax[0, 1].plot(res['t'], res['tip'][:, 1], 'r', label='sim tip y')
    if tgt is not None:
        ax[0, 1].plot(res['t'], tgt[:, -1], 'k:', label='target tip y')
    ax2 = ax[0, 1].twinx()
    ax2.plot(res['t'], res['PL'] / 1e3, 'b', alpha=0.4, label='P left')
    ax2.plot(res['t'], res['PR'] / 1e3, 'g', alpha=0.4, label='P right')
    ax2.set_ylabel('chamber pressure [kPa]'); ax2.legend(loc='upper right')
    ax[0, 1].set_xlabel('t [s]'); ax[0, 1].set_ylabel('tip y [m]'); ax[0, 1].legend()
    ax[1, 0].plot(res['t'], res['R'][:, 0], label='Rx (axial)')
    ax[1, 0].plot(res['t'], res['R'][:, 1], label='Ry (lateral)')
    ax[1, 0].set_xlabel('t [s]'); ax[1, 0].set_ylabel('base force [N]'); ax[1, 0].legend()
    ax[1, 1].plot(res['t'], res['Mz'], 'g')
    ax[1, 1].set_xlabel('t [s]'); ax[1, 1].set_ylabel('base moment [N m]')
    for a in ax.ravel():
        a.grid(True)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(f'actuator_{tag}.png', dpi=130)


# ---------------------------------------------------------------------------
if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', nargs='?', default=RUN_MODE, choices=['sim', 'ga'])
    ap.add_argument('--dP0', type=float, default=DP0)
    ap.add_argument('--freq', type=float, default=FREQ)
    ap.add_argument('--Pext', type=float, default=PEXT)
    ap.add_argument('--pop', type=int, default=GA_POP)
    ap.add_argument('--gens', type=int, default=GA_GENS)
    ap.add_argument('--noshow', action='store_true', default=not SHOW_PLOTS)
    a = ap.parse_args()
    p = default_params()

    if a.mode == 'sim':
        w = 2 * np.pi * a.freq
        res = simulate(p, lambda t: a.dP0 * np.sin(w * t), a.Pext)
        print('converged' if res['ok'] else 'DID NOT CONVERGE',
              '| max tip y = %.4f m' % np.abs(res['tip'][:, 1]).max())
        plot_results(res, p, f'dP0={a.dP0:.0f} Pa, f={a.freq} Hz, Pext={a.Pext:.0f} Pa', tag='sim')
    else:
        best, E, hist = run_ga(p, a.Pext, Np=a.pop, gens=a.gens)
        dP0, w, ph = best
        print(f'Optimal dP0={dP0:.0f} Pa, omega={w:.2f} rad/s, phase={ph:.2f}, E={E:.3e}')
        res = simulate(p, lambda t: dP0 * np.sin(w * t + ph), a.Pext)
        plot_results(res, p, f'GA optimum: dP0={dP0:.0f} Pa, f={w / 2 / np.pi:.2f} Hz',
                     tgt=target_gait(p, res['t']), tag='ga')
        plt.figure(); plt.semilogy(hist, 'o-'); plt.xlabel('generation'); plt.ylabel('best E')
        plt.grid(True); plt.savefig('actuator_ga_convergence.png', dpi=130)
    if not a.noshow:
        plt.show()

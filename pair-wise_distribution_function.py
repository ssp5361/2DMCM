"""
Pair correlation function g(dx, dy) after a steady preshear followed by a
chosen number of oscillatory training cycles.

The dynamics (affine shear, contact detection, contact kicks and contact
noise) are imported from run_delta_sweep.py, so this script uses exactly the
same engine as the training/readout sweeps. Keep both files in the same
directory.
"""
import os
import math

import numpy as np
import matplotlib.pyplot as plt
from numba import njit, prange
from mpl_toolkits.axes_grid1 import make_axes_locatable

from run_delta_sweep import build_steady_gamma_deltas, simulation_step


SNAP_DIR = "./snapshots"
PLOT_DIR = "./Plots"


@njit
def build_fractional_gamma_deltas(strain_amp, stepsize, n_cycles_frac):
    """Strain increments for n_cycles_frac oscillatory cycles (in quarters):
    0 -> +A -> 0 -> -A -> 0 per cycle, relative to the preshear strain."""
    q_steps = int(round(strain_amp / stepsize))
    n_quarters = int(round(4 * n_cycles_frac))
    total_steps = n_quarters * q_steps
    deltas = np.empty(total_steps, dtype=np.float64)
    for q in range(n_quarters):
        quarter_type = q % 4
        if quarter_type == 0 or quarter_type == 3:
            sign = 1.0
        else:
            sign = -1.0
        for s in range(q_steps):
            deltas[q * q_steps + s] = sign * stepsize
    return deltas, total_steps


@njit(parallel=True)
def run_trials_pos_osc(pos_length, pos_step, strain_amp, osc_step, n_cycles_frac,
                       num_trials, Np, D, L, L_inv, r_cut, kick, a, noise):
    """Independent trials: random initial positions, steady preshear to
    pos_length, then n_cycles_frac oscillatory cycles. Returns final positions,
    shape (num_trials, Np, D)."""
    pos_deltas, T_pos = build_steady_gamma_deltas(pos_length, pos_step, 1.0)
    osc_deltas, T_osc = build_fractional_gamma_deltas(strain_amp, osc_step, n_cycles_frac)
    end_states = np.zeros((num_trials, Np, D), dtype=np.float64)
    for k in prange(num_trials):
        pos        = np.random.rand(Np, D) * L
        collisions = np.zeros((Np, Np), dtype=np.uint8)
        distances  = np.zeros((Np, Np, D), dtype=np.float64)
        F          = np.zeros((Np, D), dtype=np.float64)
        vel        = np.zeros((Np, D), dtype=np.float64)
        # alpha_near = alpha_far = 0: contact kicks + contact noise only
        simulation_step(pos, L, L_inv, r_cut, kick, a, 0.0, 0.0, T_pos,
                        collisions, distances, F, vel, pos_deltas, noise)
        if T_osc > 0:
            simulation_step(pos, L, L_inv, r_cut, kick, a, 0.0, 0.0, T_osc,
                            collisions, distances, F, vel, osc_deltas, noise)
        end_states[k] = pos
    return end_states


@njit
def compute_gxy(positions, L, L_inv, r_max, n_bins):
    """g(dx, dy) from all ordered pairs i != j within |dx|, |dy| < r_max,
    normalized so that g = 1 for uncorrelated positions."""
    num_trials = positions.shape[0]
    Np = positions.shape[1]
    hist = np.zeros((n_bins, n_bins), dtype=np.float64)
    dbin = 2.0 * r_max / n_bins
    for t in range(num_trials):
        p = positions[t]
        for i in range(Np):
            for j in range(Np):
                if i == j:
                    continue
                rx = p[j, 0] - p[i, 0]
                ry = p[j, 1] - p[i, 1]
                rx -= L * math.floor(rx * L_inv + 0.5)
                ry -= L * math.floor(ry * L_inv + 0.5)
                if abs(rx) < r_max and abs(ry) < r_max:
                    ix = int((rx + r_max) / dbin)
                    iy = int((ry + r_max) / dbin)
                    if 0 <= ix < n_bins and 0 <= iy < n_bins:
                        hist[ix, iy] += 1.0
    density = Np / (L * L)
    hist /= (num_trials * Np * density * dbin * dbin)
    return hist


def build_protocol_curve(pos_length, strain_amp, n_cycles_frac):
    t_vals = [0.0, pos_length]
    g_vals = [0.0, pos_length]
    n_quarters = int(round(4 * n_cycles_frac))
    t_cur = pos_length
    g_cur = pos_length
    for q in range(n_quarters):
        qt = q % 4
        if qt == 0 or qt == 3:
            g_cur += strain_amp
        else:
            g_cur -= strain_amp
        t_cur += strain_amp
        t_vals.append(t_cur)
        g_vals.append(g_cur)
    return np.array(t_vals), np.array(g_vals)


def draw_protocol_inset(ax, pos_length, strain_amp, n_cycles_frac, t_min, t_max, g_min, g_max):
    inset = ax.inset_axes([0.70, 0.72, 0.30, 0.28])
    t_arr, g_arr = build_protocol_curve(pos_length, strain_amp, n_cycles_frac)
    inset.plot(t_arr, g_arr, color='magenta', linewidth=1.0)
    inset.axhline(0, color='gray', linewidth=0.4, linestyle=':')
    inset.axhline(pos_length, color='gray', linewidth=0.4, linestyle=':')
    inset.set_xlim(t_min, t_max)
    inset.set_ylim(g_min, g_max)
    inset.set_xticks([])
    inset.set_yticks([])
    inset.set_xlabel('time', fontsize=7, labelpad=1)
    inset.set_ylabel(r'$\gamma$', fontsize=8, labelpad=1)
    inset.patch.set_alpha(0.0)
    for spine in inset.spines.values():
        spine.set_linewidth(0.6)
    return inset


def pos_osc_sweep(pos_length, pos_step, strain_amp, osc_step, n_cycles_list,
                  num_trials, Np, phi, r_particle, kick, noise, D=2,
                  r_max=0.8, n_bins=400, plot_range=5.0, ncols=4,
                  vmax=None, save_snapshots=True):
    """Runs the preshear + oscillation protocol for each n_cyc in
    n_cycles_list, computes g(dx, dy), saves it to an .npz file and plots a
    grid of panels. Axes are in units of the particle radius a."""
    os.makedirs(SNAP_DIR, exist_ok=True)
    os.makedirs(PLOT_DIR, exist_ok=True)

    a = r_particle
    L = np.sqrt(Np * np.pi * a ** 2 / phi)
    L_inv = 1.0 / L
    r_cut = 4.0 * a * a

    dbin = 2.0 * r_max / n_bins
    da = np.linspace(-r_max + dbin / 2, r_max - dbin / 2, n_bins)
    db = da.copy()

    gxy_list = []
    for n_cyc in n_cycles_list:
        end_states = run_trials_pos_osc(
            pos_length, pos_step, strain_amp, osc_step, n_cyc,
            num_trials, Np, D, L, L_inv, r_cut, kick, a, noise)
        if save_snapshots:
            for i in range(num_trials):
                np.savetxt(f"{SNAP_DIR}/end_state_Np_{Np}_pf_{phi:.2f}"
                           f"_pos_{pos_length:.2f}_amp_{strain_amp:.2f}_ncyc_{n_cyc:.2f}"
                           f"_noise_{noise:.4f}_trial_{i}_{D}D.dat", end_states[i])
        gxy_list.append(compute_gxy(end_states, L, L_inv, r_max, n_bins))
        print(f"n_cyc = {n_cyc:.2f} done", flush=True)

    tag = f"pos{pos_length:.2f}_amp{strain_amp:.2f}_pf{phi:.2f}_N{Np}_noise{noise:.4f}"
    np.savez(f"{SNAP_DIR}/gxy_{tag}.npz",
             n_cycles_list=np.array(n_cycles_list), gxy=np.array(gxy_list),
             da=da, db=db, r_particle=a, phi=phi, Np=Np, num_trials=num_trials,
             kick=kick, noise=noise, pos_length=pos_length, pos_step=pos_step,
             strain_amp=strain_amp, osc_step=osc_step, r_max=r_max, n_bins=n_bins)

    # plotting
    if vmax is None:
        vmax = max(g.max() for g in gxy_list) * 0.8
    # inset zooms on the end of the preshear and the oscillation
    n_cyc_max = max(n_cycles_list)
    t_min = pos_length - strain_amp
    t_max = pos_length + 4 * n_cyc_max * strain_amp + 0.1 * strain_amp
    g_min = pos_length - 1.4 * strain_amp
    g_max = pos_length + 1.4 * strain_amp
    theta = np.linspace(0, 2 * np.pi, 300)
    extent = [da.min() / a, da.max() / a, db.min() / a, db.max() / a]
    ticks = np.array([-4, -2, 0, 2, 4])

    n_panels = len(n_cycles_list)
    nrows = int(np.ceil(n_panels / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.2 * ncols, 3.4 * nrows),
                             squeeze=False)
    for idx, (n_cyc, gxy) in enumerate(zip(n_cycles_list, gxy_list)):
        r, c = divmod(idx, ncols)
        ax = axes[r, c]
        im = ax.imshow(gxy.T, extent=extent, origin='lower', cmap='RdBu_r',
                       vmin=0, vmax=vmax)
        # dashed circle of radius a: outline of the reference particle
        ax.plot(np.cos(theta), np.sin(theta), 'y--', linewidth=0.8)
        ax.set_xlim(-plot_range, plot_range)
        ax.set_ylim(-plot_range, plot_range)
        ax.set_aspect("equal")
        ax.set_xticks(ticks)
        ax.set_yticks(ticks)
        ax.set_xlabel(r"$\Delta x / a$")
        ax.set_ylabel(r"$\Delta y / a$")
        ax.set_title(r"$n_{cyc}=%.2f$" % n_cyc)
        divider = make_axes_locatable(ax)
        cax = divider.append_axes("right", size="5%", pad=0.08)
        plt.colorbar(im, cax=cax)
        draw_protocol_inset(ax, pos_length, strain_amp, n_cyc, t_min, t_max, g_min, g_max)
    for idx in range(n_panels, nrows * ncols):
        r, c = divmod(idx, ncols)
        axes[r, c].axis('off')
    fig.suptitle(r"$\phi=%.2f,\ N=%d,\ \gamma_+=%.1f,\ \gamma_T=%.2f,\ "
                 r"\kappa=%.2f,\ \sigma=%.2f,\ n_{trials}=%d$"
                 % (phi, Np, pos_length, strain_amp, kick, noise, num_trials),
                 fontsize=12, y=1.00)
    fig.tight_layout()
    fig.savefig(f"{PLOT_DIR}/gxy_grid_{tag}.png", dpi=300, bbox_inches='tight')
    plt.show()
    return gxy_list


if __name__ == "__main__":
    # Parameters used for the cycle-by-cycle microstructure figure
    n_cycles_list = np.round(np.arange(0.0, 3.01, 0.25), 2).tolist()
    pos_osc_sweep(
        pos_length=10.0, pos_step=0.05,      # steady preshear gamma_+ = 10
        strain_amp=1.2, osc_step=0.05,       # training amplitude gamma_T = 1.2
        n_cycles_list=n_cycles_list,         # n_cyc = 0, 0.25, ..., 3
        num_trials=10,
        Np=1024, phi=0.35, r_particle=0.1,
        kick=1e-2, noise=1e-2, D=2,
        r_max=0.8, n_bins=400,               # +/- 8a, bin width 0.04a
        plot_range=5.0, ncols=4,
        vmax=10.0,                           # shared color scale; None = 0.8 * max
    )

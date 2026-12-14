DATA_DIR = "./"
PLOT_DIR = "./"

import os
os.makedirs(DATA_DIR, exist_ok=True)

from numba import njit, prange
import numpy as np
import math

try:
    _trapz = np.trapezoid
except AttributeError:
    _trapz = np.trapz


# ============================================================
# Strain protocols
# ============================================================

@njit
def build_gamma_deltas(strain_amp, step):
    n = int(round(strain_amp / step))
    T = 4 * n
    gamma_deltas = np.empty(T, dtype=np.float64)
    for t in range(n):
        gamma_deltas[t] = +step
    for t in range(n, 3 * n):
        gamma_deltas[t] = -step
    for t in range(3 * n, 4 * n):
        gamma_deltas[t] = +step
    return gamma_deltas, T


@njit
def build_steady_gamma_deltas(total_length, step, direction=1.0):
    n = int(round(total_length / step))
    gamma_deltas = np.empty(n, dtype=np.float64)
    for i in range(n):
        gamma_deltas[i] = direction * step
    return gamma_deltas, n


# ============================================================
# Affine shear and contact detection
# ============================================================

@njit
def shear(pos, gamma, L, L_inv):
    for i in range(pos.shape[0]):
        pos[i, 0] += gamma * pos[i, 1]
        if pos[i, 0] > L:  pos[i, 0] -= L
        elif pos[i, 0] < 0: pos[i, 0] += L
        if pos[i, 1] > L:  pos[i, 1] -= L
        elif pos[i, 1] < 0: pos[i, 1] += L


@njit(fastmath=True)
def collision_checker(pos, L, L_inv, r_cut, collisions, distances):
    N = pos.shape[0]
    n_coll = 0
    for i in range(N):
        for j in range(N):
            collisions[i, j] = 0
    for i in range(N):
        xi = pos[i, 0]; yi = pos[i, 1]
        for j in range(i + 1, N):
            dx = xi - pos[j, 0]; dy = yi - pos[j, 1]
            dx -= L * math.floor(dx * L_inv + 0.5)
            dy -= L * math.floor(dy * L_inv + 0.5)
            distances[i, j, 0] = dx; distances[i, j, 1] = dy
            dist = dx * dx + dy * dy
            if dist < r_cut:
                collisions[i, j] = 1; n_coll += 1
    return n_coll


# ============================================================
# Kicks: direct contact + RPY (alpha_near, alpha_far knobs) + noise
# ============================================================

@njit(fastmath=True)
def apply_HI_kicks(pos, L, L_inv, kick, a, alpha_near, alpha_far,
                   collisions, distances, F, vel, noise=0.0):
    N = pos.shape[0]
    a2 = a * a
    two_a = 2.0 * a
    noise_std = noise if noise > 0.0 else 0.0 #math.sqrt(noise)

    for i in range(N):
        F[i, 0] = 0.0
        F[i, 1] = 0.0
    for i in range(N):
        for j in range(i + 1, N):
            if collisions[i, j]:
                rx = distances[i, j, 0]
                ry = distances[i, j, 1]
                r2 = rx * rx + ry * ry
                if r2 == 0.0:
                    continue
                inv_r = 1.0 / math.sqrt(r2)
                fx = kick * rx * inv_r
                fy = kick * ry * inv_r
                F[i, 0] += fx; F[i, 1] += fy
                F[j, 0] -= fx; F[j, 1] -= fy

                if noise_std > 0.0:
                    F[i, 0] += np.random.normal(0.0, noise_std)
                    F[i, 1] += np.random.normal(0.0, noise_std)
                    F[j, 0] += np.random.normal(0.0, noise_std)
                    F[j, 1] += np.random.normal(0.0, noise_std)

    both_zero = (alpha_near == 0.0) and (alpha_far == 0.0)
    if both_zero:
        for k in range(N):
            vel[k, 0] = 0.0
            vel[k, 1] = 0.0
    else:
        for k in range(N):
            ux = 0.0
            uy = 0.0
            for l in range(N):
                if l == k:
                    continue
                fxl = F[l, 0]
                fyl = F[l, 1]
                if fxl == 0.0 and fyl == 0.0:
                    continue
                if k < l:
                    pair_in_contact = collisions[k, l]
                else:
                    pair_in_contact = collisions[l, k]
                if pair_in_contact:
                    alpha = alpha_near
                else:
                    alpha = alpha_far
                if alpha == 0.0:
                    continue
                dx = pos[k, 0] - pos[l, 0]
                dy = pos[k, 1] - pos[l, 1]
                dx -= L * math.floor(dx * L_inv + 0.5)
                dy -= L * math.floor(dy * L_inv + 0.5)
                r2 = dx * dx + dy * dy
                if r2 == 0.0:
                    ux += alpha * fxl
                    uy += alpha * fyl
                    continue
                r = math.sqrt(r2)
                inv_r = 1.0 / r
                rxh = dx * inv_r
                ryh = dy * inv_r
                if r >= two_a:
                    pref = 0.75 * a * inv_r
                    c1 = pref * (1.0 + (2.0 / 3.0) * a2 / r2)
                    c2 = pref * (1.0 - 2.0 * a2 / r2)
                else:
                    c1 = 1.0 - (9.0 / 32.0) * r / a
                    c2 = (3.0 / 32.0) * r / a
                Mxx = c1 + c2 * rxh * rxh
                Mxy = c2 * rxh * ryh
                Myy = c1 + c2 * ryh * ryh
                ux += alpha * (Mxx * fxl + Mxy * fyl)
                uy += alpha * (Mxy * fxl + Myy * fyl)
            vel[k, 0] = ux
            vel[k, 1] = uy

    for k in range(N):
        pos[k, 0] += F[k, 0] + vel[k, 0]
        pos[k, 1] += F[k, 1] + vel[k, 1]
        if pos[k, 0] > L:  pos[k, 0] -= L
        elif pos[k, 0] < 0: pos[k, 0] += L
        if pos[k, 1] > L:  pos[k, 1] -= L
        elif pos[k, 1] < 0: pos[k, 1] += L


@njit(fastmath=True)
def simulation_step(pos, L, L_inv, r_cut, kick, a, alpha_near, alpha_far,
                    T, collisions, distances, F, vel, gamma_deltas, noise=0.0):
    for t in range(T):
        shear(pos, gamma_deltas[t], L, L_inv)
        collision_checker(pos, L, L_inv, r_cut, collisions, distances)
        apply_HI_kicks(pos, L, L_inv, kick, a, alpha_near, alpha_far,
                       collisions, distances, F, vel, noise)


# ============================================================
# Readout
# ============================================================

@njit(fastmath=True)
def readout_substep_events(pos, gamma_step, L, L_inv, r_cut,
                           coll_curr, coll_prev, distances):
    shear(pos, gamma_step, L, L_inv)
    N = pos.shape[0]
    n_new = 0
    for i in range(N):
        xi = pos[i, 0]; yi = pos[i, 1]
        for j in range(i + 1, N):
            dx = xi - pos[j, 0]; dy = yi - pos[j, 1]
            dx -= L * math.floor(dx * L_inv + 0.5)
            dy -= L * math.floor(dy * L_inv + 0.5)
            distances[i, j, 0] = dx; distances[i, j, 1] = dy
            d2 = dx * dx + dy * dy
            in_contact = 1 if d2 < r_cut else 0
            if in_contact and not coll_prev[i, j]:
                n_new += 1
            coll_curr[i, j] = in_contact
    for i in range(N):
        for j in range(i + 1, N):
            coll_prev[i, j] = coll_curr[i, j]
    return n_new


@njit(parallel=True)
def run_match_protocol(
    strain_amp, stepsize, num_trials, n_cycles,
    Np, D, L, L_inv, r_cut, kick, a, alpha_near, alpha_far,
    rand_length, rand_step, readout_length, readout_step_size,
    noise=0.0,
):
    rand_deltas, T_rand = build_steady_gamma_deltas(rand_length, rand_step, 1.0)
    osc_deltas,  T_osc  = build_gamma_deltas(strain_amp, stepsize)
    read_pos,    T_read = build_steady_gamma_deltas(readout_length, readout_step_size,  1.0)
    read_neg,    _      = build_steady_gamma_deltas(readout_length, readout_step_size, -1.0)

    act_pos = np.zeros((T_read, num_trials), dtype=np.int64)
    act_neg = np.zeros((T_read, num_trials), dtype=np.int64)
    # two independent training realizations per trial (one per readout branch)
    activity_train = np.zeros((n_cycles, 2 * num_trials), dtype=np.int64)

    for k in prange(num_trials):
        collisions = np.zeros((Np, Np), dtype=np.uint8)
        coll_prev  = np.zeros((Np, Np), dtype=np.uint8)
        coll_curr  = np.zeros((Np, Np), dtype=np.uint8)
        distances  = np.zeros((Np, Np, D), dtype=np.float64)
        F          = np.zeros((Np, D), dtype=np.float64)
        vel        = np.zeros((Np, D), dtype=np.float64)

        pos = np.random.rand(Np, D) * L
        simulation_step(pos, L, L_inv, r_cut, kick, a, alpha_near, alpha_far,
                        T_rand, collisions, distances, F, vel, rand_deltas, noise)
        for c in range(n_cycles):
            cycle_count = 0
            for t in range(T_osc):
                shear(pos, osc_deltas[t], L, L_inv)
                cycle_count += collision_checker(pos, L, L_inv, r_cut, collisions, distances)
                apply_HI_kicks(pos, L, L_inv, kick, a, alpha_near, alpha_far,
                               collisions, distances, F, vel, noise)
            activity_train[c, k] = cycle_count
        collision_checker(pos, L, L_inv, r_cut, coll_prev, distances)
        for z in range(T_read):
            act_pos[z, k] = readout_substep_events(
                pos, read_pos[z], L, L_inv, r_cut,
                coll_curr, coll_prev, distances)

        pos = np.random.rand(Np, D) * L
        simulation_step(pos, L, L_inv, r_cut, kick, a, alpha_near, alpha_far,
                        T_rand, collisions, distances, F, vel, rand_deltas, noise)
        for c in range(n_cycles):
            cycle_count = 0
            for t in range(T_osc):
                shear(pos, osc_deltas[t], L, L_inv)
                cycle_count += collision_checker(pos, L, L_inv, r_cut, collisions, distances)
                apply_HI_kicks(pos, L, L_inv, kick, a, alpha_near, alpha_far,
                               collisions, distances, F, vel, noise)
            activity_train[c, num_trials + k] = cycle_count
        half = T_osc // 2
        simulation_step(pos, L, L_inv, r_cut, kick, a, alpha_near, alpha_far,
                        half, collisions, distances, F, vel, osc_deltas, noise)
        collision_checker(pos, L, L_inv, r_cut, coll_prev, distances)
        for z in range(T_read):
            act_neg[z, k] = readout_substep_events(
                pos, read_neg[z], L, L_inv, r_cut,
                coll_curr, coll_prev, distances)

    return act_pos, act_neg, activity_train


@njit(parallel=True)
def run_break_protocol(
    strain_amp, stepsize, num_trials, n_cycles,
    Np, D, L, L_inv, r_cut, kick, a, alpha_near, alpha_far,
    rand_length, rand_step, readout_length, readout_step_size,
    noise=0.0,
):
    rand_deltas, T_rand = build_steady_gamma_deltas(rand_length, rand_step, 1.0)
    osc_deltas,  T_osc  = build_gamma_deltas(strain_amp, stepsize)
    read_pos,    T_read = build_steady_gamma_deltas(readout_length, readout_step_size,  1.0)
    read_neg,    _      = build_steady_gamma_deltas(readout_length, readout_step_size, -1.0)

    act_pos = np.zeros((T_read, num_trials), dtype=np.int64)
    act_neg = np.zeros((T_read, num_trials), dtype=np.int64)
    activity_train = np.zeros((n_cycles, num_trials), dtype=np.int64)

    for k in prange(num_trials):
        collisions = np.zeros((Np, Np), dtype=np.uint8)
        coll_prev  = np.zeros((Np, Np), dtype=np.uint8)
        coll_curr  = np.zeros((Np, Np), dtype=np.uint8)
        distances  = np.zeros((Np, Np, D), dtype=np.float64)
        F          = np.zeros((Np, D), dtype=np.float64)
        vel        = np.zeros((Np, D), dtype=np.float64)

        pos_trained = np.random.rand(Np, D) * L
        simulation_step(pos_trained, L, L_inv, r_cut, kick, a, alpha_near, alpha_far,
                        T_rand, collisions, distances, F, vel, rand_deltas, noise)
        for c in range(n_cycles):
            cycle_count = 0
            for t in range(T_osc):
                shear(pos_trained, osc_deltas[t], L, L_inv)
                cycle_count += collision_checker(pos_trained, L, L_inv, r_cut, collisions, distances)
                apply_HI_kicks(pos_trained, L, L_inv, kick, a, alpha_near, alpha_far,
                               collisions, distances, F, vel, noise)
            activity_train[c, k] = cycle_count

        pos = pos_trained.copy()
        collision_checker(pos, L, L_inv, r_cut, coll_prev, distances)
        for z in range(T_read):
            act_pos[z, k] = readout_substep_events(
                pos, read_pos[z], L, L_inv, r_cut,
                coll_curr, coll_prev, distances)

        pos = pos_trained.copy()
        collision_checker(pos, L, L_inv, r_cut, coll_prev, distances)
        for z in range(T_read):
            act_neg[z, k] = readout_substep_events(
                pos, read_neg[z], L, L_inv, r_cut,
                coll_curr, coll_prev, distances)

    return act_pos, act_neg, activity_train


import time
import pickle

# ============================================================
# Delta measure
# ============================================================

def _cumulative_delta(act_pos, act_neg, readout_step):
    x = np.arange(1, act_pos.shape[0] + 1) * readout_step
    num_trials = act_pos.shape[1]

    pos_cum_trials = np.zeros_like(act_pos, dtype=float)
    neg_cum_trials = np.zeros_like(act_neg, dtype=float)
    delta_trials = np.zeros(num_trials)
    for t in range(num_trials):
        pos_cum_trials[:, t] = np.cumsum(act_pos[:, t])
        neg_cum_trials[:, t] = np.cumsum(act_neg[:, t])
        delta_trials[t] = float(_trapz(np.abs(pos_cum_trials[:, t] - neg_cum_trials[:, t]), x))

    return x, pos_cum_trials, neg_cum_trials, delta_trials


def _delta_measure(gamma_T, alpha_near, alpha_far, phi, Np, r_particle, kick, D,
                    stepsize, n_cycles, rand_length, rand_step,
                    readout_length, readout_step, num_trials, noise=0.0):
    """Run match+break protocols at one gamma_T, alpha setting. Returns
    per-trial delta_match/delta_break arrays, the per-trial readout
    curves, and ALL independent training-activity realizations pooled
    together (training doesn't depend on match vs break -- only the
    readout does)."""
    L     = np.sqrt(Np * np.pi * r_particle ** 2 / phi)
    L_inv = 1.0 / L
    r_cut = 4 * r_particle * r_particle
    a     = r_particle

    ap_m, an_m, activity_train_m = run_match_protocol(
        gamma_T, stepsize, num_trials, n_cycles,
        Np, D, L, L_inv, r_cut, kick, a, alpha_near, alpha_far,
        rand_length, rand_step, readout_length, readout_step, noise)
    ap_b, an_b, activity_train_b = run_break_protocol(
        gamma_T, stepsize, num_trials, n_cycles,
        Np, D, L, L_inv, r_cut, kick, a, alpha_near, alpha_far,
        rand_length, rand_step, readout_length, readout_step, noise)

    x, pos_match_trials, neg_match_trials, dm_trials = _cumulative_delta(ap_m, an_m, readout_step)
    _, pos_break_trials, neg_break_trials, db_trials = _cumulative_delta(ap_b, an_b, readout_step)

    # pool all independent training realizations: match gives 2*num_trials,
    # break gives num_trials -> 3*num_trials total, all equally valid draws
    activity_train_all = np.concatenate([activity_train_m, activity_train_b], axis=1)

    return (dm_trials, db_trials, x,
            pos_match_trials, neg_match_trials,
            pos_break_trials, neg_break_trials,
            activity_train_all)


def compute_delta_curves(gamma_T_list, phi, Np, r_particle, kick, D,
                          stepsize, n_cycles, rand_length, rand_step,
                          readout_length, readout_step, num_trials,
                          alpha_near, alpha_far,
                          noise=0.0,
                          checkpoint_path=None,
                          resume=False):
    """
    Sweep gamma_T at a single, explicitly-specified (alpha_near, alpha_far)
    setting. Saves raw per-trial delta values, per-trial readout curves,
    and pooled per-cycle training activity (collisions/cycle, one column
    per independent training realization) for every gamma_T. No
    averaging happens here -- do that at plot/analysis time.
    """
    gamma_arr = np.array(gamma_T_list)
    n = len(gamma_T_list)

    delta_match_trials = np.full((n, num_trials), np.nan)
    delta_break_trials = np.full((n, num_trials), np.nan)
    readout_cache = {}
    training_cache = {}
    start_i = 0

    if resume and checkpoint_path is not None:
        try:
            ckpt = np.load(checkpoint_path, allow_pickle=True)
            if not np.array_equal(ckpt['gamma_arr'], gamma_arr):
                print("  [resume requested, but checkpoint's gamma_arr doesn't match "
                      "current gamma_T_list -- starting fresh instead]")
            else:
                start_i = int(ckpt['n_completed'])
                delta_match_trials = ckpt['delta_match_trials'].copy()
                delta_break_trials = ckpt['delta_break_trials'].copy()
                cache_path = str(checkpoint_path) + '.readout_cache.pkl'
                try:
                    with open(cache_path, 'rb') as f:
                        readout_cache = pickle.load(f)
                except FileNotFoundError:
                    readout_cache = {}
                training_cache_path = str(checkpoint_path) + '.training_cache.pkl'
                try:
                    with open(training_cache_path, 'rb') as f:
                        training_cache = pickle.load(f)
                except FileNotFoundError:
                    training_cache = {}
                print(f"  [resuming from checkpoint: {start_i}/{n} gamma_T points "
                      f"already done, {len(readout_cache)} cached readout curves, "
                      f"{len(training_cache)} cached training curves]")
        except FileNotFoundError:
            print("  [resume requested, but no checkpoint found -- starting fresh]")

    def _checkpoint(up_to_i):
        if checkpoint_path is None:
            return
        np.savez(checkpoint_path,
                 gamma_arr=gamma_arr,
                 delta_match_trials=delta_match_trials,
                 delta_break_trials=delta_break_trials,
                 phi=phi, n_cycles=n_cycles, num_trials=num_trials,
                 alpha_near=alpha_near, alpha_far=alpha_far, noise=noise,
                 n_completed=up_to_i)
        with open(str(checkpoint_path) + '.readout_cache.pkl', 'wb') as f:
            pickle.dump(readout_cache, f)
        with open(str(checkpoint_path) + '.training_cache.pkl', 'wb') as f:
            pickle.dump(training_cache, f)
        print(f"  [checkpoint saved: {up_to_i}/{n} gamma_T points done]", flush=True)

    try:
        for i in range(start_i, n):
            gamma_T = gamma_T_list[i]
            t0 = time.time()

            (dm_trials, db_trials, x,
             pos_match_trials, neg_match_trials,
             pos_break_trials, neg_break_trials,
             activity_train_all) = _delta_measure(
                gamma_T, alpha_near, alpha_far, phi, Np, r_particle, kick, D,
                stepsize, n_cycles, rand_length, rand_step,
                readout_length, readout_step, num_trials, noise)
            delta_match_trials[i] = dm_trials
            delta_break_trials[i] = db_trials

            readout_cache[gamma_T] = dict(
                x=x,
                pos_match_trials=pos_match_trials,
                neg_match_trials=neg_match_trials,
                pos_break_trials=pos_break_trials,
                neg_break_trials=neg_break_trials)

            training_cache[gamma_T] = dict(activity_train=activity_train_all)

            elapsed = time.time() - t0
            print(f"gamma_T={gamma_T:.2f}  ({elapsed:.1f}s)", flush=True)

            _checkpoint(i + 1)

    except Exception as e:
        print(f"\n!! Error at gamma_T={gamma_T:.2f} (point {i}/{n}): {e}")
        if checkpoint_path:
            print(f"   Partial results checkpointed. Resume with resume=True, "
                  f"checkpoint_path={checkpoint_path!r}.")
        else:
            print("   No checkpoint_path was given, so partial results are NOT saved.")
        raise

    return dict(gamma_arr=gamma_arr,
                delta_match_trials=delta_match_trials,
                delta_break_trials=delta_break_trials,
                phi=phi, n_cycles=n_cycles, num_trials=num_trials,
                alpha_near=alpha_near, alpha_far=alpha_far, noise=noise,
                readout_cache=readout_cache,
                training_cache=training_cache)


def compute_readout_curves(gamma_T_list, readout_cache):
    n = len(gamma_T_list)
    x = None
    T_read = None
    num_trials = None
    for g in gamma_T_list:
        if g in readout_cache:
            x = readout_cache[g]['x']
            T_read = len(x)
            num_trials = readout_cache[g]['pos_match_trials'].shape[1]
            break
    if x is None:
        raise ValueError("None of gamma_T_list found in readout_cache.")

    pos_match_trials = np.zeros((n, T_read, num_trials))
    neg_match_trials = np.zeros((n, T_read, num_trials))
    pos_break_trials = np.zeros((n, T_read, num_trials))
    neg_break_trials = np.zeros((n, T_read, num_trials))

    for i, gamma_T in enumerate(gamma_T_list):
        c = readout_cache[gamma_T]
        pos_match_trials[i] = c['pos_match_trials']
        neg_match_trials[i] = c['neg_match_trials']
        pos_break_trials[i] = c['pos_break_trials']
        neg_break_trials[i] = c['neg_break_trials']

    return dict(gamma_examples=np.array(gamma_T_list), x=x,
                pos_match_trials=pos_match_trials,
                neg_match_trials=neg_match_trials,
                pos_break_trials=pos_break_trials,
                neg_break_trials=neg_break_trials)


def compute_training_curves(gamma_T_list, training_cache):
    """
    Reshapes the cached, pooled training-activity realizations for every
    gamma_T into one flat array, shape (n_gamma, n_cycles, 3*num_trials).
    All columns are independent draws of "collisions per cycle during
    training at this gamma_T" -- no match/break distinction, since
    training doesn't depend on which readout protocol follows it.
    """
    n = len(gamma_T_list)
    n_cycles = None
    n_realizations = None
    for g in gamma_T_list:
        if g in training_cache:
            n_cycles, n_realizations = training_cache[g]['activity_train'].shape
            break
    if n_cycles is None:
        raise ValueError("None of gamma_T_list found in training_cache.")

    activity_train = np.zeros((n, n_cycles, n_realizations))
    for i, gamma_T in enumerate(gamma_T_list):
        activity_train[i] = training_cache[gamma_T]['activity_train']

    return dict(gamma_examples=np.array(gamma_T_list), activity_train=activity_train)

if __name__ == "__main__":
    common = dict(
        phi=0.35, Np=1024, r_particle=0.1, kick=1e-2, D=2,
        stepsize=0.05, n_cycles=10000,
        rand_length=10.0, rand_step=0.05,
        readout_length=10.0, readout_step=0.1,
        num_trials=20,
        alpha_near=0.0, alpha_far=0.0,   # kick-only; set both to 1.0 for full HI
        noise=0.01,
    )
    gamma_T_list = np.round(np.arange(0.0, 5.01, 0.1), 4).tolist()
    gmin, gmax = min(gamma_T_list), max(gamma_T_list)
    save_tag = (f"g{gmin:.1f}-{gmax:.1f}_ncyc{common['n_cycles']}"
                f"_phi{common['phi']:.2f}_N{common['Np']}_ntrials{common['num_trials']}"
                f"_an{common['alpha_near']:.1f}_af{common['alpha_far']:.1f}"
                f"_noise{common['noise']:.4f}")

    delta_data = compute_delta_curves(
        gamma_T_list,
        checkpoint_path=f"{DATA_DIR}/delta_sweep_checkpoint_{save_tag}.npz",
        resume=True,   # set True to continue from a previous partial run
        **common)
    readout_data = compute_readout_curves(gamma_T_list, delta_data['readout_cache'])
    training_data = compute_training_curves(gamma_T_list, delta_data['training_cache'])

    np.savez(f"{DATA_DIR}/delta_sweep_data_{save_tag}.npz",
             **{k: v for k, v in delta_data.items() if k not in ('readout_cache', 'training_cache')})
    np.savez(f"{DATA_DIR}/readout_examples_data_{save_tag}.npz", **readout_data,
             n_cycles=common['n_cycles'], num_trials=common['num_trials'])
    np.savez(f"{DATA_DIR}/training_activity_data_{save_tag}.npz", **training_data,
             n_cycles=common['n_cycles'], num_trials=common['num_trials'])
    print(f"Saved delta_sweep_data_{save_tag}.npz, readout_examples_data_{save_tag}.npz, "
          f"and training_activity_data_{save_tag}.npz")

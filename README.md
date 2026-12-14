# Memory of direction and amplitude in a minimal model of cyclically sheared suspensions

Simulation code accompanying the manuscript submitted to *Physical Review E*.

The model is a 2D kinematic random-organization model. At each strain increment,
particles are sheared affinely; every overlapping pair (r < 2a) is pushed apart by a
repulsive kick of size κ, and each particle of the pair receives an independent
Gaussian displacement with standard deviation σ per Cartesian component. No
hydrodynamic interactions are included.

## Files

| File | Purpose |
|---|---|
| `run_delta_sweep.py` | Core engine. Trains the system at each amplitude γ_T, then runs the *match* and *break* readout protocols, and saves training activity, readout curves and the asymmetry δ. Produces the data for the phase-transition, readout and δ figures. |
| `pair-wise_distribution_function.py` | Computes the pair correlation function g(Δx, Δy) after a steady preshear followed by a chosen number of oscillatory cycles. Imports the engine from `run_delta_sweep.py`, so both scripts use identical dynamics. Produces the data for the microstructure figures. |

## Requirements

* Python >= 3.9
* `numpy`, `numba`
* `matplotlib` (plotting in `pair-wise_distribution_function.py` only)

Both scripts must be in the same directory. Trials run in parallel with
`numba.prange`; set the number of threads with `export NUMBA_NUM_THREADS=<n>`.

## Implementation notes

* **Pair search.** All pairs are checked at every step, O(N²), for clarity. A cell list gives identical results and is faster, but is not needed to reproduce the paper.
* **Boundaries.** Periodic, with affine shear applied directly to particle positions (no Lees-Edwards boundaries). We verified that Lees-Edwards boundaries do not change the results reported in the paper.
* **Hydrodynamics.** `apply_HI_kicks` retains optional Rotne-Prager-Yamakawa terms controlled by `alpha_near` and `alpha_far`. All results in the paper use `alpha_near = alpha_far = 0`, for which the function reduces to contact kicks plus contact noise.
* **Kicks.** All kicks and noise displacements at a step are computed from the same configuration and applied simultaneously.
* **Readout.** The readout is purely affine (no kicks, no noise) and counts *new* contacts at each readout increment.
* **Random numbers.** No fixed seed is set, so reruns reproduce the results statistically, within the reported error bars, rather than bit for bit.

## 1. `run_delta_sweep.py`

### Run

```bash
python run_delta_sweep.py
```

Parameters are set in the `common` dictionary under `if __name__ == "__main__":`.

| Parameter | Paper value | Meaning |
|---|---|---|
| `phi` | 0.35 | area fraction φ |
| `Np` | 1024 | number of particles |
| `r_particle` | 0.1 | particle radius a; box side L = a√(N π / φ) |
| `kick` | 0.01 | repulsive kick κ (= 0.1a) |
| `noise` | 0.01 | Gaussian noise standard deviation σ per component |
| `stepsize` | 0.05 | strain increment during training |
| `n_cycles` | 10000 | number of training cycles |
| `rand_length`, `rand_step` | 10.0, 0.05 | initial steady preshear γ₊ and its increment |
| `readout_length`, `readout_step` | 10.0, 0.1 | readout strain and its increment |
| `num_trials` | 20 | independent realizations per γ_T |
| `alpha_near`, `alpha_far` | 0, 0 | hydrodynamics off |
| `gamma_T_list` | 0.0 to 5.0, step 0.1 | training amplitudes |

Each γ_T should be a multiple of `stepsize`.

**Runtime.** The full sweep is expensive: O(N²) work per step, 10⁴ cycles, and up to
400 steps per cycle at γ_T = 5. Expect several days on a multicore workstation.
For a quick check, use for example
`n_cycles=200, num_trials=4` and `gamma_T_list = [0.4, 1.4, 3.0]`.

**Checkpointing.** Results are checkpointed after every γ_T. With `resume=True`,
an interrupted run continues from the last completed amplitude.

### Protocols

* **Training.** Random initial positions, steady preshear to γ₊ = 10, then `n_cycles` triangular cycles 0 → +γ_T → −γ_T → 0.
* **Match pair.** Realization 1 is read out in the + direction. An independent realization 2 receives one extra half cycle (0 → +γ_T → 0) and is read out in the − direction. Both readouts continue the shear at the end of training but differ in direction relative to the preshear, so the pair probes the memory of the preshear.
* **Break pair.** One trained state is copied and read out in both + and − directions, measuring the asymmetry left at the end of training, whatever its origin.

### Outputs

All files are written to `DATA_DIR` with the tag
`g{min}-{max}_ncyc{n}_phi{φ}_N{N}_ntrials{n}_an{α}_af{α}_noise{σ}`.

| File | Contents |
|---|---|
| `training_activity_data_{tag}.npz` | `gamma_examples` (n_γ,); `activity_train` (n_γ, n_cycles, 3·num_trials): contacts summed over all steps of each training cycle, pooled over all independent training realizations (2 from match, 1 from break per trial) |
| `readout_examples_data_{tag}.npz` | `gamma_examples`; `x` (readout strain); `pos_match_trials`, `neg_match_trials`, `pos_break_trials`, `neg_break_trials` (n_γ, T_read, num_trials): cumulative new contacts C(γ) |
| `delta_sweep_data_{tag}.npz` | `gamma_arr`; `delta_match_trials`, `delta_break_trials` (n_γ, num_trials): unnormalized δ = ∫ \|C₊ − C₋\| dγ; run parameters |
| `delta_sweep_checkpoint_{tag}.npz` and `.pkl` caches | checkpoint data for resuming |

### Analysis

```python
import numpy as np

tag = "g0.0-5.0_ncyc10000_phi0.35_N1024_ntrials20_an0.0_af0.0_noise0.0100"
Np = 1024

# Absorbing-state transition: steady-state activity per particle
d = np.load(f"training_activity_data_{tag}.npz")
g, act = d["gamma_examples"], d["activity_train"]
steady = act[:, -1000:, :].mean(axis=1) / Np        # (n_γ, realizations)
mean, std = steady.mean(axis=1), steady.std(axis=1)
gamma_c_lower = g[np.where(mean > 0)[0][0] - 1]      # last absorbing amplitude

# Approach to the absorbing state at one amplitude
i = np.argmin(abs(g - 2.0))
decay = act[i].mean(axis=1) / act[i, 0].mean()      # normalized to cycle 1

# Readout curves and their derivative
r = np.load(f"readout_examples_data_{tag}.npz")
x = r["x"]
C_plus  = r["pos_match_trials"][i].mean(axis=1) / Np
C_minus = r["neg_match_trials"][i].mean(axis=1) / Np
dC_plus = np.gradient(C_plus, x)                     # peaks near γ_T

# Asymmetry δ, normalized by the untrained value at γ_T = 0
s = np.load(f"delta_sweep_data_{tag}.npz")
ref = s["delta_match_trials"][0].mean()
delta_match = s["delta_match_trials"] / ref
delta_break = s["delta_break_trials"] / ref
```

The erasure strain γ*_m is the γ_T at which `delta_match.mean(axis=1)` reaches its minimum.

## 2. `pair-wise_distribution_function.py`

### Run

```bash
python pair-wise_distribution_function.py
```

Parameters are set under `if __name__ == "__main__":`. The defaults reproduce the
cycle-by-cycle microstructure figure:

| Parameter | Value | Meaning |
|---|---|---|
| `Np`, `phi`, `r_particle` | 1024, 0.35, 0.1 | system |
| `kick`, `noise` | 0.01, 0.01 | κ and σ |
| `pos_length`, `pos_step` | 10.0, 0.05 | steady preshear γ₊ and its increment |
| `strain_amp`, `osc_step` | 1.2, 0.05 | training amplitude γ_T and its increment |
| `n_cycles_list` | 0, 0.25, ..., 3 | number of training cycles for each panel |
| `num_trials` | 10 | independent realizations per panel |
| `r_max`, `n_bins` | 0.8, 400 | histogram half-width ±8a, bin width 0.04a |
| `plot_range` | 5.0 | plotted range ±5a |
| `vmax` | 10.0 | shared upper limit of the color scale (`None` uses 0.8 × the largest value) |

Each panel uses the final positions after the given number of cycles. Quarter cycles
end at the turning points (γ₊ ± γ_T), and integer and half-integer cycles end at the
reference strain γ₊.

g(Δx, Δy) is a histogram of all ordered pairs with |Δx|, |Δy| < `r_max`, normalized as

g(Δx, Δy) = ⟨ Σ_{i≠j} δ_D(Δ − r_ij) ⟩ / (N ρ),  ρ = N / L²,

so that g = 1 for uncorrelated positions. In the plots, the dashed circle of radius a
outlines the reference particle; contact occurs at 2a.

### Outputs

| File | Contents |
|---|---|
| `snapshots/gxy_pos{γ₊}_amp{γ_T}_pf{φ}_N{N}_noise{σ}.npz` | `gxy` (n_panels, n_bins, n_bins); `n_cycles_list`; bin centers `da`, `db` (simulation units); run parameters |
| `snapshots/end_state_*.dat` | final particle positions (N × 2) for every trial and n_cyc |
| `Plots/gxy_grid_{tag}.png` | grid of g(Δx, Δy) panels, axes in units of a, with protocol insets |

### Analysis

```python
import numpy as np
import matplotlib.pyplot as plt

d = np.load("snapshots/gxy_pos10.00_amp1.20_pf0.35_N1024_noise0.0100.npz")
a = float(d["r_particle"])
extent = [d["da"].min() / a, d["da"].max() / a, d["db"].min() / a, d["db"].max() / a]

k = 4                                   # panel index, n_cyc = d["n_cycles_list"][k]
plt.imshow(d["gxy"][k].T, extent=extent, origin="lower", cmap="RdBu_r")
plt.xlim(-5, 5); plt.ylim(-5, 5)
# Compression axis: Δy = −Δx; extension axis: Δy = +Δx.
```

The saved end states can be reused for other structural measures, such as angular
profiles of g at contact or three-point correlations, without rerunning the dynamics.

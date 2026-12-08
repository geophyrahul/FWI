# FWI — Full Waveform Inversion (Reduced-Space and Extended-Space)

Python/[Devito](https://www.devitoproject.org/) implementations of 2D acoustic Full Waveform Inversion (FWI), comparing **classical reduced-space** optimisers with an **extended-space (augmented-Lagrangian / extended-source)** formulation. The methods are tested on two benchmarks: the synthetic **Camembert** cross-well model and the **Marmousi** model.

> All rights reserved — see [LICENSE](LICENSE).

---

## Contents

1. [Background](#background)
2. [Methods](#methods)
3. [Test models and acquisition](#test-models-and-acquisition)
4. [Repository layout](#repository-layout)
5. [Notebooks](#notebooks)
6. [Worker modules](#worker-modules)
7. [Results](#results)
8. [Environment and how to run](#environment-and-how-to-run)
9. [Data and what is not in the repository](#data-and-what-is-not-in-the-repository)
10. [Known issues](#known-issues)

---

## Background

FWI estimates a subsurface velocity model `m` by minimising the misfit between observed seismic data and data simulated by solving the wave equation:

```
Φ(m) = ½ · || d_obs − F(m) ||²
```

The problem is non-linear and prone to *cycle skipping* when the starting model is poor or the data lack low frequencies. Two things are used to deal with this throughout the repository:

- **Frequency continuation (multiscale).** The inversion starts at low frequencies and moves to higher ones. The Marmousi runs use Ricker peak frequencies of **3 → 5 → 7 → 9 Hz** with matching band-pass windows (2–6, 4–8, 6–10, 8–12 Hz).
- **Shot-level parallelism.** Shots are independent until their contributions are summed, so they are spread over a pool of worker processes.

## Methods

### Reduced-space FWI (classical)

The wave-equation constraint is eliminated and the data misfit `Φ(m)` is minimised directly. Gradients come from the adjoint-state method. Three optimisers are implemented:

| Optimiser | Description |
|---|---|
| **SD** | Steepest descent with a Gauss-Newton step length |
| **GN** | Gauss-Newton, with the linear system solved by conjugate gradients (Hessian-vector products) |
| **L-BFGS** | Limited-memory quasi-Newton (L-BFGS-B) |

In the reduced-space notebooks the optimisers are **chained**: SD runs first, GN continues from where SD stopped, and L-BFGS continues from where GN stopped. A saturation criterion (window 5, relative tolerance 1e-3, minimum 8 iterations) can end a stage early.

### Extended-space FWI (ES-FWI)

Instead of minimising the misfit directly, the wave-equation constraint is relaxed. At every outer iteration:

1. A scalar step length `α` is estimated from a background forward/adjoint pass (**Workflow 1**).
2. An **extended source** is built — a correction term spread over the whole grid, derived from the adjoint of the scaled data residual and added to the physical point source.
3. The extended source is re-propagated through the *current* velocity model (**Workflow 2**) to give the extended wavefield and the gradient.
4. The model is updated, in squared-slowness space, so that it explains the extended wavefield with the physical source alone. The update is a damped, point-by-point least-squares step with box constraints and a non-monotone backtracking line search. The running-sum multiplier `delta_d` is carried across iterations.

The water layer in the Marmousi model is held fixed because the update never touches it.

## Test models and acquisition

| | Camembert | Marmousi |
|---|---|---|
| Type | Synthetic cross-well transmission | Surface reflection |
| Model | Circular anomaly, 4.6 km/s, in a 4.0 km/s background | `mar_vel.mat` / `mar_vel3.mat`, downsampled to 62.5 m (56 × 272 cells) |
| Starting model | Homogeneous 4.0 km/s background (no anomaly) | Smoothed Marmousi, a linear min→max depth trend, or a ray-tomography model |
| Shots / receivers | 14 sources / 170 receivers | 24 shots / 400 receivers (ES notebooks); 40 shots per iteration (reduced-space notebooks) |
| Spacing | 35.5 m, 100-cell absorbing layer | 62.5 m |
| Recording time | — | `tn` = 13.5 s (ES notebooks) |
| Source | Ricker wavelet, 3 Hz (reduced-space) | Ricker wavelet, 3 → 5 → 7 → 9 Hz |

Starting-model variants for Marmousi:

- **Smoothed Marmousi** from `mar_vel.mat`.
- **Linear start**: velocity rises linearly with depth from the true minimum (top) to the true maximum (bottom) and is constant in x.
- **Ray-tomography start**: an unsmoothed model from ray-based tomography, with the true model used only to generate synthetic data.

## Repository layout

```
FWI/
├── README.md
├── LICENSE
├── .gitignore
│
├── Marmousi_ES_FWI.ipynb                          # ES-FWI, Marmousi, step by step
├── Marmousi_ES_FWI_Extrapolated.ipynb             # ES-FWI, extrapolated (linear) start
├── Marmousi_ES_FWI_linear_start_ref_workflow.ipynb# ES-FWI using the Camembert reference workflow
├── Marmousi_ES_FWI_full_code.py                   # standalone terminal version of the ES-FWI notebook
├── Camembert_ES_FWI(1).ipynb                      # ES-FWI on the Camembert model
├── Camembert_Reduced_Space_FWI(1).ipynb           # SD → GN → L-BFGS on the Camembert model
├── Reduced_Space_FWI_Marmousi(2).ipynb            # reduced-space FWI, Marmousi
├── Reduced_Space_FWI_Marmousi(3).ipynb            # reduced-space FWI, Marmousi (later revision)
├── Reduced_Space_FWI_Ray-Model(unsmoothened).ipynb# reduced-space FWI from a ray-tomography start
├── Reduced_FWI_for_paper.ipynb                    # reduced-space FWI with paper-style figures
│
├── es_fwi_worker.py                               # shot-level workers (Marmousi/Camembert ES notebooks)
├── marmousi_es_fwi_worker.py                      # workers used by Marmousi_ES_FWI_full_code.py / notebook
├── marmousi_es_fwi_wf_worker.py                   # workers for the WF1/WF2 reference workflow
├── camembert_fwi_worker.py                        # workers for the Camembert reduced-space notebook
├── fwi_worker.py                                  # workers for the Marmousi reduced-space notebooks
├── source.py                                      # custom Devito point source (user wavelet)
│
├── mar_vel.mat                                    # Marmousi velocity model
├── mar_vel3.mat                                   # Marmousi velocity model (variant)
│
└── results/                                       # saved figures, logs, run manifests
    ├── README.md                                  # index of the results folders
    ├── fwi_outputs/                               # ray-model reduced-space runs (+ run_manifest.json)
    ├── marmousi_es_fwi_results/                   # Marmousi ES-FWI runs
    ├── marmousi_es_fwi_results_Extrapolated/      # Marmousi ES-FWI, extrapolated start
    └── Camembert/                                 # Camembert ES and reduced-space runs
```

## Notebooks

| Notebook | Method | Model | Worker module |
|---|---|---|---|
| `Marmousi_ES_FWI.ipynb` | Extended-space | Marmousi | `marmousi_es_fwi_worker.py` |
| `Marmousi_ES_FWI_Extrapolated.ipynb` | Extended-space | Marmousi, linear start | `es_fwi_worker.py` |
| `Marmousi_ES_FWI_linear_start_ref_workflow.ipynb` | Extended-space, WF1 → α, WF2 → gradient, frequency continuation | Marmousi (`mar_vel3.mat`), linear start | `marmousi_es_fwi_wf_worker.py` |
| `Camembert_ES_FWI(1).ipynb` | Extended-space | Camembert | `es_fwi_worker.py` |
| `Camembert_Reduced_Space_FWI(1).ipynb` | SD → GN → L-BFGS | Camembert, 3 Hz | `camembert_fwi_worker.py` |
| `Reduced_Space_FWI_Marmousi(2).ipynb`, `(3)` | SD, GN-CG, L-BFGS-B | Marmousi (`mar_vel.mat` start) | `fwi_worker.py` |
| `Reduced_Space_FWI_Ray-Model(unsmoothened).ipynb` | SD → GN → L-BFGS with frequency continuation | Marmousi, ray-tomography start | `fwi_worker.py` |
| `Reduced_FWI_for_paper.ipynb` | Reduced-space, step-length study and L-BFGS | Marmousi | `source.py` |

## Worker modules

Every `*_worker.py` follows the same pattern:

- Each worker process calls `init_worker()` **once** at start-up. It builds its own private Devito `Model`, `AcquisitionGeometry` and `AcousticWaveSolver`. Compiled Devito operators cannot be pickled, so each worker compiles its own copy.
- After that, each task is a small function call that receives a shot index and the *current* velocity (or model perturbation) array, and returns a small per-shot result: a receiver gather, a `(phi_i, grad_i)` pair, or a Hessian-vector product.
- Large static data (observed data, source wavelet, coordinates) is sent once through `initargs`, not on every call.
- Workers must be started with a **`spawn`** multiprocessing context so each one is a clean interpreter that imports Devito itself.
- Devito is not imported at module level in some workers, so `OMP_NUM_THREADS` can be set per worker before the OpenMP runtime loads.

## Results

All saved outputs are in [`results/`](results/) — see [`results/README.md`](results/README.md) for an index.

| Folder | Contents |
|---|---|
| `results/fwi_outputs/` | Ray-model reduced-space runs. Three runs have a `run_manifest.json` recording the grid (272 × 56 at 62.5 m), the frequency bands, the stopping criterion and per-stage misfit values for SD, GN and L-BFGS. |
| `results/marmousi_es_fwi_results/` | Marmousi ES-FWI: per-iteration model snapshots and logs. |
| `results/marmousi_es_fwi_results_Extrapolated/` | Marmousi ES-FWI from the extrapolated starting model. |
| `results/Camembert/` | Camembert ES-FWI (serial and multiscale) and reduced-space runs. |

To compare runs, read the misfit values in `run_manifest.json` and the `run.log` file in each run folder. Misfit values are only comparable within the same frequency stage and data setup.

## Environment and how to run

**Requirements**

- Python 3 with [Devito](https://www.devitoproject.org/), NumPy, SciPy, Matplotlib, `segyio`, and Jupyter. PyTorch is also listed in the notebooks' environment notes.
- A C compiler with OpenMP. The notebooks set `DEVITO_PLATFORM=cpu64`, `DEVITO_LANGUAGE=openmp` and `DEVITO_LOGGING=WARNING`.
- A multi-core CPU. The notebooks use CPU only (no GPU).

**Running a notebook**

1. Start Jupyter **from the repository root**. The notebooks import the worker modules and load the `.mat` files from the current directory.
2. Open the notebook you want and run the cells in order. The first cells configure Devito and the CPU pool.
3. Some notebooks contain absolute paths from the original machine, such as `/home/simlab_gpu03/Rahul_FWI/mar_vel.mat`. Change these to your local path.

**Running the standalone Marmousi ES-FWI script**

```bash
python Marmousi_ES_FWI_full_code.py                 # default settings
python Marmousi_ES_FWI_full_code.py --niter 50      # choose the iteration count
nohup python Marmousi_ES_FWI_full_code.py > es_fwi.out 2>&1 &   # keep running after the terminal closes
```

This needs `marmousi_es_fwi_worker.py` and `mar_vel.mat` in the same folder. Figures are saved as PNG/GIF files in `results/marmousi_es_fwi_results/run_<date>_<time>/` instead of being shown on screen. Use `--data` and `--outdir` to change the input file and output folder.

## Data and what is not in the repository

To stay within GitHub's file-size limits, the following are **not** stored in git (see `.gitignore`):

- Raw arrays: `*.npy`, `*.npz`
- Animations: `*.gif`
- Backup copies of notebooks: `*.bak`
- The virtual environment: `.venv/`
- Figures over 1 MB in `results/fwi_outputs/`

`Camembert_Reduced_Space_FWI(1).ipynb` had a 107 MB output cell (cell 44). It was cleared in this repository because GitHub rejects files over 100 MB. Re-run the notebook to regenerate it.

## Known issues

- Notebooks reference worker modules and data files by relative path, so they only work when started from the repository root.
- Some notebooks contain absolute paths from the original machine and must be edited before running elsewhere.
- Notebooks write their outputs to the folder names set inside each notebook, which are not necessarily under `results/`.
- Several of the large notebooks (20–40 MB) contain embedded figure outputs, so they are slow to open in the browser.

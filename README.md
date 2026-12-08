# FWI — Full Waveform Inversion (Marmousi / Camembert)

## Repository layout

| Path | What it is |
|---|---|
| `Marmousi_ES_FWI*.ipynb`, `Marmousi_ES_FWI_full_code.py` | Marmousi evolution-strategy (ES) FWI: notebooks and a standalone script |
| `Camembert_ES_FWI(1).ipynb`, `Camembert_Reduced_Space_FWI(1).ipynb` | Camembert test model: ES and reduced-space FWI |
| `Reduced_*.ipynb` | Reduced-space FWI (Marmousi, ray-model, paper figures) |
| `*_worker.py`, `source.py` | Worker modules imported by the notebooks/scripts (Devito forward/adjoint solves) |
| `mar_vel.mat`, `mar_vel3.mat` | Marmousi velocity models used as input |
| `results/` | Saved figures, logs and run manifests (see `results/README.md`) |

Notebooks and scripts import the worker modules and load the `.mat` files from the repository root, so run them from there. Some notebooks contain absolute paths from the original machine (`/home/simlab_gpu03/Rahul_FWI/...`); edit these to your local path. New notebook runs write to the folder names used in each notebook, not necessarily `results/`.

Raw arrays (`.npy`/`.npz`), animations (`.gif`), backups (`.bak`) and the virtual environment are excluded via `.gitignore`.

---

# Full Waveform Inversion (FWI) – Python Workflow (Single-Cell Summary)

1. **Environment Setup**
   - Install required libraries: numpy, scipy, matplotlib, devito
   - Configure CPU/GPU settings if needed

2. **Model Initialization**
   - Define computational grid (nx, nz, dx, dz, nt, dt)
   - Create initial velocity model (smooth/starting model)

3. **True Model (Synthetic Case)**
   - Define true subsurface model with anomalies
   - Used only for testing and generating observed data

4. **Survey Geometry**
   - Define source locations (shots)
   - Define receiver locations
   - Define wavelet (e.g., Ricker wavelet)

5. **Forward Modeling**
   - Solve acoustic wave equation
   - Generate synthetic seismic data from model

6. **Observed Data**
   - Use field data OR simulate using true model
   - Store as d_obs

7. **Misfit Function**
   - Define objective function:
     Φ(m) = 0.5 * ||d_obs - d_syn||²

8. **Gradient Computation (Adjoint-State Method)**
   - Forward propagate wavefield
   - Compute residual (d_obs - d_syn)
   - Backpropagate residuals (adjoint wavefield)
   - Cross-correlate to obtain gradient

9. **Optimization Loop**
   - For each iteration:
     - Run forward modeling → d_syn
     - Compute residual
     - Compute misfit
     - Compute gradient
     - Update model:
       m_new = m_old - α * gradient

10. **Regularization (Optional)**
    - Apply smoothing (Gaussian filter)
    - Add constraints (TV, damping)

11. **Multi-Scale Strategy**
    - Start inversion with low frequencies
    - Gradually include higher frequencies

12. **Stopping Criteria**
    - Max iterations reached OR
    - Misfit convergence achieved

13. **Visualization & Validation**
    - Plot updated velocity model
    - Compare observed vs synthetic data

14. **Extensions**
    - Multi-shot inversion
    - Elastic/anisotropic FWI
    - 3D inversion
    - Advanced optimizers (L-BFGS, Adam)

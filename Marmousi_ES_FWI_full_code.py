"""
Marmousi Extended-Space FWI (Devito) -- standalone terminal version of Marmousi_ES_FWI.ipynb.

Run from a terminal with a Python that has Devito installed, e.g.

    /home/simlab_gpu03/miniconda3/bin/python Marmousi_ES_FWI_full_code.py
    /home/simlab_gpu03/miniconda3/bin/python Marmousi_ES_FWI_full_code.py --niter 50

(plain `python` in the Rahul_FWI folder is the .venv Python 3.6, which has no Devito.)
For a long run that keeps going after the terminal is closed:

    nohup /home/simlab_gpu03/miniconda3/bin/python Marmousi_ES_FWI_full_code.py > es_fwi.out 2>&1 &

Needs marmousi_es_fwi_worker.py in the same folder. All figures are saved as
PNG/GIF files in the run folder (marmousi_es_fwi_results/run_<date>_<time>/)
instead of being shown on screen.
"""
import os
import sys
import time
import logging
import argparse
import ctypes
import ctypes.util
import multiprocessing
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import scipy.io as sio
from scipy.ndimage import zoom, gaussian_filter
import matplotlib
matplotlib.use("Agg")            # no display needed -- every figure is saved to a file
import matplotlib.pyplot as plt
import matplotlib.animation as animation

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)         # so the worker module is found from any working directory

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(message)s")
logger = logging.getLogger("es_fwi")


def parse_args():
    p = argparse.ArgumentParser(description="Marmousi extended-space FWI")
    p.add_argument("--niter", type=int, default=200, help="number of ES-FWI iterations")
    p.add_argument("--eps", type=float, default=1e-3, help="damping of the update, relative to max(grad2)")
    p.add_argument("--step", type=float, default=3.0, help="initial STEP_SCALE (halved when the misfit goes up)")
    p.add_argument("--dual", action="store_true", help="use the augmented-Lagrangian dual term")
    p.add_argument("--snapshot-every", type=int, default=5, help="save a model .npy every N iterations")
    p.add_argument("--workers", type=int, default=0, help="worker processes (0 = cpu_count // 4)")
    p.add_argument("--data", default=os.path.join(HERE, "mar_vel.mat"), help="path to mar_vel.mat")
    p.add_argument("--outdir", default=os.path.join(HERE, "results", "marmousi_es_fwi_results"))
    return p.parse_args()


def patch_libc_allocator():
    """Workaround for "Couldn't find `libc`'s `posix_memalign`" on some HPC setups."""
    from devito.data.allocators import PosixAllocator

    def _find_libc():
        handle = ctypes.util.find_library('c')
        if handle:
            try:
                return ctypes.CDLL(handle)
            except OSError:
                pass
        for candidate in ('libc.so.6', '/lib/x86_64-linux-gnu/libc.so.6',
                          '/lib64/libc.so.6', '/usr/lib64/libc.so.6',
                          '/usr/lib/x86_64-linux-gnu/libc.so.6'):
            try:
                return ctypes.CDLL(candidate)
            except OSError:
                continue
        return ctypes.CDLL(None)

    PosixAllocator.lib = _find_libc()
    PosixAllocator._attempted_init = True


def bandpass_fft_hamming(wav, dt, fmin, fmax, width=1.0, pad_factor=2):
    n = len(wav); n_pad = int(n*pad_factor)
    wav_p = np.pad(wav, (n_pad, n_pad), mode='reflect')
    W = np.fft.rfft(wav_p); f = np.fft.rfftfreq(len(wav_p), dt)
    fr = np.zeros(len(f))
    for i, freq in enumerate(f):
        if freq < fmin-width:                    fr[i] = 0.0
        elif fmin-width <= freq <= fmin+width:    fr[i] = 0.54 - 0.46*np.cos(np.pi*(freq-(fmin-width))/(2*width))
        elif fmin+width < freq < fmax-width:      fr[i] = 1.0
        elif fmax-width <= freq <= fmax+width:    fr[i] = 0.54 + 0.46*np.cos(np.pi*(freq-(fmax-width))/(2*width))
        else:                                     fr[i] = 0.0
    W *= fr
    return np.fft.irfft(W, len(wav_p))[n_pad:n_pad+n]


def main():
    args = parse_args()

    from devito import configuration, SubDomain
    configuration['log-level'] = 'WARNING'
    configuration['opt-options']['par-nested'] = 10**6  # disable nested OpenMP (Devito bug: invalid/racy code in sparse src/rec loops)
    patch_libc_allocator()
    from examples.seismic import Model, AcquisitionGeometry
    import marmousi_es_fwi_worker as es_fwi_worker

    SAVE_DIR = os.path.join(args.outdir, time.strftime("run_%Y%m%d_%H%M%S"))
    PNG_DIR = os.path.join(SAVE_DIR, "pngs")
    os.makedirs(PNG_DIR, exist_ok=True)
    file_handler = logging.FileHandler(os.path.join(SAVE_DIR, "run.log"), mode="w")
    file_handler.setFormatter(logging.Formatter("%(asctime)s - %(levelname)s - %(message)s"))
    logger.addHandler(file_handler)

    # ------------------------------------------------------------------
    # True model, downsampled to 62.5 m, and a smoothed starting model
    # ------------------------------------------------------------------
    v_true_ms = sio.loadmat(args.data)["v"].astype(np.float32)        # (nz, nx), m/s, 31.25 m
    CURRENT_SPACING, TARGET_SPACING = 31.25, 62.50
    v_true_ms = zoom(v_true_ms, CURRENT_SPACING / TARGET_SPACING, order=3).astype(np.float32)

    SIGMA = 5
    WATER_CELLS = int(np.argmax(np.abs(v_true_ms.mean(axis=1) - v_true_ms[0, 0]) > 0.5))
    v0_ms = v_true_ms.copy()
    v0_ms[WATER_CELLS:, :] = gaussian_filter(v_true_ms[WATER_CELLS:, :], sigma=SIGMA, mode='nearest')

    spacing = (TARGET_SPACING, TARGET_SPACING)
    origin = (0., 0.)
    nbl = 20

    class PhysicalDomain(SubDomain):
        name = 'phys'

        def define(self, dimensions):
            x, z = dimensions
            return {x: ('middle', nbl, nbl), z: ('middle', nbl, nbl)}

    # Devito convention: vp in km/s, arrays ordered (nx, nz)
    vp_true = (v_true_ms / 1000.0).T.copy(order='C').astype(np.float32)
    vp_start = (v0_ms / 1000.0).T.copy(order='C').astype(np.float32)
    nx, nz = vp_true.shape
    shape = (nx, nz)
    true_model = Model(vp=vp_true, origin=origin, shape=shape, spacing=spacing,
                       nbl=nbl, space_order=4, subdomains=(PhysicalDomain(),), bcs='damp')
    ext = [0, nx*spacing[0]/1000, nz*spacing[1]/1000, 0]
    logger.info(f"Grid: nx={nx}, nz={nz}, spacing={spacing} m, water layer = {WATER_CELLS} cells")

    fig, ax = plt.subplots(2, 1, figsize=(9, 6.5))
    for a, V, t in zip(ax, [vp_true, vp_start], ['true', f'starting (smoothed, sigma={SIGMA})']):
        im = a.imshow(V.T, cmap='jet', aspect='auto', vmin=vp_true.min(), vmax=vp_true.max(), extent=ext)
        a.set_title(t, loc='left'); a.set_xlabel('x (km)'); a.set_ylabel('depth (km)')
        plt.colorbar(im, ax=a, label='Vp (km/s)', fraction=0.046, pad=0.02)
    plt.tight_layout(); fig.savefig(os.path.join(SAVE_DIR, "true_and_starting_model.png"), dpi=120); plt.close(fig)

    # ------------------------------------------------------------------
    # Acquisition geometry and the 2-6 Hz band-passed wavelet
    # ------------------------------------------------------------------
    NUM_SOURCES, NUM_RECEIVERS = 24, 400
    SRC_DEPTH_IDX, REC_DEPTH_IDX = 0, 3
    x_sources = np.linspace(5, nx - 5, NUM_SOURCES).round().astype(int)
    source_locations = np.zeros((NUM_SOURCES, 2))
    source_locations[:, 0] = x_sources * spacing[0]
    source_locations[:, 1] = SRC_DEPTH_IDX * spacing[1]
    xr = np.linspace(1, nx, NUM_RECEIVERS).round().astype(int)
    rec_coordinates = np.zeros((NUM_RECEIVERS, 2))
    rec_coordinates[:, 0] = xr * spacing[0]
    rec_coordinates[:, 1] = REC_DEPTH_IDX * spacing[1]

    t0, tn, f0 = 0.00, 13500, 0.0030
    geometry = AcquisitionGeometry(true_model, rec_coordinates, source_locations[0:1],
                                   t0, tn, f0=f0, src_type='Ricker')
    # All solves use this FIXED time step (Model.critical_dt drifts when vp changes)
    DT, NT = geometry.dt, geometry.nt
    # geometry.src builds a new Ricker on every access, so the wavelet is passed explicitly
    wav_hamming = bandpass_fft_hamming(geometry.src.data[:, 0].copy(), DT / 1000.0,
                                       fmin=2.0, fmax=6.0).astype(np.float32)
    n_shots, nrecs = NUM_SOURCES, NUM_RECEIVERS
    logger.info(f"dt = {DT:.4f} ms, nt = {NT}, shots = {n_shots}, receivers = {nrecs}")

    # ------------------------------------------------------------------
    # Worker pool and observed data
    # ------------------------------------------------------------------
    mp_ctx = multiprocessing.get_context("spawn")
    NUM_WORKERS = args.workers or min(n_shots, max(1, (os.cpu_count() or 2) // 4))
    OMP_THREADS_PER_WORKER = max(1, (os.cpu_count() or 1) // NUM_WORKERS)
    logger.info(f"{NUM_WORKERS} worker processes x {OMP_THREADS_PER_WORKER} OpenMP threads")

    common_initargs = (shape, origin, spacing, nbl, 4, vp_true, rec_coordinates,
                       source_locations, DT, NT, wav_hamming)

    t_obs = time.time()
    d_obs = np.zeros((n_shots, NT, nrecs), dtype=np.float32)
    with ProcessPoolExecutor(max_workers=NUM_WORKERS, mp_context=mp_ctx,
                             initializer=es_fwi_worker.init_worker,
                             initargs=common_initargs + (None, OMP_THREADS_PER_WORKER)) as pool_stage1:
        futures = [pool_stage1.submit(es_fwi_worker.forward_shot, i, vp_true) for i in range(n_shots)]
        for fut in as_completed(futures):
            isrc, rec_data = fut.result()
            d_obs[isrc] = rec_data
    logger.info(f"d_obs computed in {time.time() - t_obs:.1f} s")

    pool = ProcessPoolExecutor(max_workers=NUM_WORKERS, mp_context=mp_ctx,
                               initializer=es_fwi_worker.init_worker,
                               initargs=common_initargs + (d_obs, OMP_THREADS_PER_WORKER))

    # ------------------------------------------------------------------
    # Extended-space FWI loop (see the notebook markdown for the formulas)
    # ------------------------------------------------------------------
    VP_MIN, VP_MAX = float(vp_true.min()), float(vp_true.max())
    EPS, STEP_SCALE, USE_DUAL = args.eps, args.step, args.dual

    def model_rms_error(vp_phys):
        return float(np.sqrt(np.mean((vp_phys - vp_true)[:, WATER_CELLS:] ** 2)))

    def update_with_box(vp_phys, grad, grad2, step):
        """Damped, box-constrained update in squared slowness. Returns the new vp."""
        m = 1.0 / vp_phys.astype(np.float64) ** 2
        g = grad[nbl:-nbl, nbl:-nbl]
        h = grad2[nbl:-nbl, nbl:-nbl]
        dm = step * g / (h + EPS * h.max())
        dm[:, :WATER_CELLS] = 0.0          # keep the (known) water layer fixed
        m_new = np.clip(m + dm, 1.0 / VP_MAX ** 2, 1.0 / VP_MIN ** 2)
        logger.info(f"  max|dm|={np.max(np.abs(dm)):.4e}  max(m)={np.max(m):.4e}")
        return (1.0 / np.sqrt(m_new)).astype(np.float32)

    vp = vp_start.copy()
    misfits, alphas, model_err = [], [], []
    vp_snapshots = {}
    dual = [np.zeros((NT, nrecs), dtype=np.float32) for _ in range(n_shots)] if USE_DUAL else [None] * n_shots

    logger.info("=" * 60)
    logger.info(f"Save directory : {SAVE_DIR}")
    logger.info(f"Iterations     : {args.niter}")
    logger.info(f"EPS / STEP_SCALE / USE_DUAL: {EPS} / {STEP_SCALE} / {USE_DUAL}")
    logger.info(f"Start model RMS error: {model_rms_error(vp_start):.4f} km/s")
    logger.info("=" * 60)
    run_t0 = time.time()

    try:
        for iter_idx in range(args.niter):
            iter_t0 = time.time()

            # Pass 1: misfit and step length alpha
            num = den = objective = 0.0
            futures = [pool.submit(es_fwi_worker.alpha_pass_shot, i, vp, dual[i]) for i in range(n_shots)]
            for fut in as_completed(futures):
                _, num_i, den_i, obj_i = fut.result()
                num += num_i; den += den_i; objective += obj_i
            alpha = num / den

            if misfits and objective > misfits[-1]:
                STEP_SCALE *= 0.5
                logger.info(f"  misfit increased -> STEP_SCALE halved to {STEP_SCALE:g}")

            # Pass 2: extended wavefield -> grad, grad2
            grad = 0.0
            grad2 = 0.0
            futures = [pool.submit(es_fwi_worker.gradient_pass_shot, i, vp, alpha, dual[i])
                       for i in range(n_shots)]
            for fut in as_completed(futures):
                i, grad_i, grad2_i, ext_residual_i = fut.result()
                grad = grad + grad_i
                grad2 = grad2 + grad2_i
                if USE_DUAL:
                    dual[i] = dual[i] + ext_residual_i

            vp = update_with_box(vp, grad, grad2, STEP_SCALE)

            misfits.append(objective)      # misfit of the model this iteration started from
            alphas.append(alpha)
            model_err.append(model_rms_error(vp))

            fig, ax = plt.subplots(figsize=(9, 3.2))
            im = ax.imshow(vp.T, cmap="jet", aspect="auto", vmin=VP_MIN, vmax=VP_MAX, extent=ext)
            ax.set_title(f"ES-FWI iter {iter_idx + 1}/{args.niter}  (phi={objective:.3e}, alpha={alpha:.2e})", loc="left")
            ax.set_xlabel("x (km)"); ax.set_ylabel("depth (km)")
            plt.colorbar(im, ax=ax, label="Vp (km/s)", fraction=0.046, pad=0.02)
            plt.tight_layout(); fig.savefig(os.path.join(PNG_DIR, f"iter_{iter_idx + 1:04d}.png"), dpi=110); plt.close(fig)

            if (iter_idx + 1) % args.snapshot_every == 0 or (iter_idx + 1) == args.niter:
                vp_snapshots[iter_idx + 1] = vp.copy()
                np.save(os.path.join(SAVE_DIR, f"model_vp_iter_{iter_idx + 1:03d}.npy"), vp)
            np.save(os.path.join(SAVE_DIR, "misfits.npy"), np.array(misfits))
            np.save(os.path.join(SAVE_DIR, "alphas.npy"), np.array(alphas))
            np.save(os.path.join(SAVE_DIR, "model_rms_error.npy"), np.array(model_err))

            logger.info(f"Iteration {iter_idx + 1}/{args.niter} done in {time.time() - iter_t0:.1f}s  "
                        f"phi={objective:.4e}  alpha={alpha:.4e}  model RMS err={model_err[-1]:.4f} km/s")
        logger.info(f"Extended-space FWI finished in {time.time() - run_t0:.1f}s")
    except KeyboardInterrupt:
        logger.info("Interrupted (Ctrl+C) -- saving plots of the iterations done so far.")
    finally:
        pool.shutdown(wait=True)

    if not misfits:
        logger.info("No iterations finished -- nothing to plot.")
        return
    np.save(os.path.join(SAVE_DIR, "vp_final.npy"), vp)
    vp_snapshots.setdefault(len(misfits), vp.copy())

    # ------------------------------------------------------------------
    # Result figures (saved to SAVE_DIR)
    # ------------------------------------------------------------------
    its = range(1, len(misfits) + 1)
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    ax[0].semilogy(its, misfits, "o-", ms=3); ax[0].set_title("Misfit")
    ax[1].plot(its, alphas, "o-", ms=3, color="tab:orange"); ax[1].set_title("Step length alpha")
    ax[2].plot(its, model_err, "o-", ms=3, color="tab:green"); ax[2].set_title("RMS(vp - vp_true) below water, km/s")
    for a in ax:
        a.set_xlabel("iteration"); a.grid(True, which="both", alpha=0.3)
    plt.tight_layout(); fig.savefig(os.path.join(SAVE_DIR, "convergence.png"), dpi=120); plt.close(fig)

    final_it = max(vp_snapshots)
    vp_final = vp_snapshots[final_it]
    fig, ax = plt.subplots(4, 1, figsize=(9, 12), sharex=True)
    for a, (t, V) in zip(ax[:3], [("true", vp_true), ("starting", vp_start), (f"ES-FWI iter {final_it}", vp_final)]):
        im = a.imshow(V.T, cmap="jet", aspect="auto", vmin=VP_MIN, vmax=VP_MAX, extent=ext)
        a.set_title(t, loc="left"); a.set_ylabel("depth (km)")
        plt.colorbar(im, ax=a, label="Vp (km/s)", fraction=0.046, pad=0.02)
    D = vp_final - vp_start
    d = float(np.max(np.abs(D))) + 1e-12
    im = ax[3].imshow(D.T, cmap="seismic", aspect="auto", vmin=-d, vmax=d, extent=ext)
    ax[3].set_title(f"iter {final_it} - starting  (max|dvp| = {d * 1000:.1f} m/s)", loc="left")
    ax[3].set_ylabel("depth (km)"); ax[3].set_xlabel("x (km)")
    plt.colorbar(im, ax=ax[3], label="dvp (km/s)", fraction=0.046, pad=0.02)
    plt.tight_layout(); fig.savefig(os.path.join(SAVE_DIR, "final_models.png"), dpi=120); plt.close(fig)

    frame_iters = sorted(vp_snapshots)
    fig, ax = plt.subplots(figsize=(9, 3.2))
    im = ax.imshow(vp_snapshots[frame_iters[0]].T, cmap="jet", aspect="auto", vmin=VP_MIN, vmax=VP_MAX, extent=ext)
    title = ax.set_title("", loc="left")
    ax.set_xlabel("x (km)"); ax.set_ylabel("depth (km)")
    plt.colorbar(im, ax=ax, label="Vp (km/s)", fraction=0.046, pad=0.02)
    plt.tight_layout()

    def _frame(k):
        im.set_data(vp_snapshots[frame_iters[k]].T)
        title.set_text(f"ES-FWI iter {frame_iters[k]}")
        return im, title

    animation.FuncAnimation(fig, _frame, frames=len(frame_iters), interval=150).save(
        os.path.join(SAVE_DIR, "es_fwi_convergence.gif"), writer=animation.PillowWriter(fps=4))
    plt.close(fig)
    logger.info(f"All results saved in {SAVE_DIR}")


if __name__ == "__main__":     # required: worker processes re-import this file ('spawn')
    main()

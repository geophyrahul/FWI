"""
camembert_fwi_worker.py -- persistent per-process worker for shot-level FWI
parallelism on the crosswell camembert model.

Each worker process spawned by the ProcessPoolExecutor built in the
"Parallel Worker Pool" section of the notebook calls init_worker() exactly
once, when it starts (via the executor's `initializer=` hook). init_worker()
builds this worker's own private Devito Model / AcquisitionGeometry /
AcousticWaveSolver from the small set of plain-Python/NumPy arguments it is
given -- compiled Devito Operators are not picklable, so every worker has to
build (and JIT-compile) its own copy once, rather than receiving one from
the main process.

After that, every per-shot task below (run_forward_true / run_forward_syn /
run_gradient / run_hessian_vector) is a small, pickle-friendly function
call: it receives a shot index, the CURRENT velocity/model-perturbation
array (the model changes every optimizer iteration, so this has to travel
with every call -- nothing about it is cached between tasks), and the
current Ricker peak frequency + band-limited wavelet (this worker rebuilds
its geometry/solver only when the frequency actually changed since its last
task -- see _ensure_frequency, needed because this notebook's RICKER_FREQS_HZ
sweep can run more than one frequency stage against the same persistent
pool). Each function returns a small per-shot result -- a receiver gather,
or a (phi_i, grad_i) / (Hg_i, dU2_i) pair -- which the main process
accumulates exactly as the old serial loop did.
"""
import os

import numpy as np

# ---- populated once per worker process by init_worker() -------------------
_true_model = None      # fixed for the whole run; only used for d_obs
_model = None            # this worker's own mutable "current" model
_geometry = None
_solver = None
_src_coordinates = None
_rec_coordinates = None
_t0 = None
_tn = None
_space_order = None
_cur_freq_tag = None    # last f_peak_hz this worker's geometry/solver was built for


def init_worker(vp_true_phys, shape, origin, spacing, nbl, space_order,
                 src_coordinates, rec_coordinates, t0, tn,
                 omp_threads, devito_platform, devito_language):
    """Runs once, at start-up, in each worker process the pool creates."""
    global _true_model, _model, _src_coordinates, _rec_coordinates, _t0, _tn, _space_order

    os.environ["DEVITO_PLATFORM"] = devito_platform
    os.environ["DEVITO_LANGUAGE"] = devito_language
    os.environ["DEVITO_LOGGING"] = "WARNING"
    os.environ["OMP_NUM_THREADS"] = str(omp_threads)

    from devito import configuration, SubDomain
    configuration["log-level"] = "WARNING"
    from examples.seismic import Model

    class PhysicalDomain(SubDomain):
        name = "phys"

        def define(self, dimensions):
            x, z = dimensions
            return {x: ("middle", nbl, nbl), z: ("middle", nbl, nbl)}

    phys = PhysicalDomain()
    _true_model = Model(vp=vp_true_phys, origin=origin, shape=shape, spacing=spacing,
                         nbl=nbl, space_order=space_order, subdomains=(phys,), bcs="damp")
    # This worker's mutable "current" model -- vp gets overwritten from the
    # array passed in with every run_forward_syn / run_gradient /
    # run_hessian_vector call, so its initial values here don't matter.
    _model = Model(vp=vp_true_phys.copy(), origin=origin, shape=shape, spacing=spacing,
                    nbl=nbl, space_order=space_order, subdomains=(phys,), bcs="damp")

    _src_coordinates = src_coordinates
    _rec_coordinates = rec_coordinates
    _t0, _tn, _space_order = t0, tn, space_order


def _ensure_frequency(f_peak_hz, wavelet):
    """(Re)builds this worker's geometry + solver only if the stage frequency changed."""
    global _geometry, _solver, _cur_freq_tag
    if _cur_freq_tag == f_peak_hz:
        return
    from examples.seismic import AcquisitionGeometry
    from examples.seismic.acoustic import AcousticWaveSolver

    f0_khz = f_peak_hz / 1000.0
    _geometry = AcquisitionGeometry(_true_model, _rec_coordinates, _src_coordinates[0:1],
                                     _t0, _tn, f0=f0_khz, src_type="Ricker")
    _geometry.src.data[:] = wavelet[:, None]
    _solver = AcousticWaveSolver(_true_model, _geometry, space_order=_space_order)
    _cur_freq_tag = f_peak_hz


def run_forward_true(isrc, f_peak_hz, wavelet):
    """One shot, forward-modelled through the TRUE model -- used for d_obs."""
    _ensure_frequency(f_peak_hz, wavelet)
    _geometry.src_positions = _src_coordinates[isrc:isrc + 1, :]
    rec, _, _ = _solver.forward(vp=_true_model.vp)
    return isrc, np.array(rec.data[:], dtype=np.float32)


def run_forward_syn(isrc, f_peak_hz, wavelet, vp_data):
    """One shot, forward-modelled through the CURRENT model -- d_syn."""
    _ensure_frequency(f_peak_hz, wavelet)
    _model.vp.data[:] = vp_data
    _geometry.src_positions = _src_coordinates[isrc:isrc + 1, :]
    rec, _, _ = _solver.forward(vp=_model.vp)
    return isrc, np.array(rec.data[:], dtype=np.float32)


def run_gradient(isrc, f_peak_hz, wavelet, vp_data, d_obs_i):
    """One shot's forward + adjoint pass -- returns (phi_i, grad_i)."""
    import gc

    _ensure_frequency(f_peak_hz, wavelet)
    _model.vp.data[:] = vp_data
    _geometry.src_positions = _src_coordinates[isrc:isrc + 1, :]

    rec_syn, u0, _ = _solver.forward(vp=_model.vp, save=True)
    residual = _geometry.new_rec(name="res")
    residual.data[:] = rec_syn.data[:] - d_obs_i
    phi_i = 0.5 * float(np.sum(residual.data ** 2))

    grad_i, _ = _solver.gradient(rec=residual, u=u0, vp=_model.vp)
    grad_arr = np.array(grad_i.data[:], dtype=np.float32)

    del rec_syn, u0, residual, grad_i
    gc.collect()
    return isrc, phi_i, grad_arr


def run_hessian_vector(isrc, f_peak_hz, wavelet, vp_data, dm_dir_data, scale):
    """One shot's forward + Jacobian + adjoint pass -- returns (Hg_i, dU2_i)."""
    import gc

    from devito import Function

    _ensure_frequency(f_peak_hz, wavelet)
    _model.vp.data[:] = vp_data

    dm_dir = Function(name="dm", grid=_model.vp.grid, space_order=0)
    dm_dir.data[:] = dm_dir_data

    _geometry.src_positions = _src_coordinates[isrc:isrc + 1, :]
    _, u0, _ = _solver.forward(vp=_model.vp, save=True)
    du, _, _, _ = _solver.jacobian(dmin=dm_dir, vp=_model.vp)

    dU2_i = float(np.sum(du.data.astype(np.float64) ** 2)) / (scale ** 2)
    hg_i, _ = _solver.gradient(rec=du, u=u0, vp=_model.vp)
    hg_arr = np.array(hg_i.data[:], dtype=np.float32)

    del u0, du, hg_i
    gc.collect()
    return isrc, hg_arr, dU2_i

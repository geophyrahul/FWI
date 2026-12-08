"""
marmousi_es_fwi_wf_worker.py - shot-level workers for the AL-FWI / ES-FWI loop in
Marmousi_ES_FWI_ref.ipynb (the Camembert_ES_FWI1 algorithm applied to Marmousi).

Each worker process builds its own Devito Model / geometry / solver ONCE (init_worker)
and then processes one shot per task. Only NumPy arrays cross the process boundary,
so nothing Devito-related has to be pickled.

Devito is deliberately NOT imported at module level: OMP_NUM_THREADS has to be set
in init_worker() before Devito (and its OpenMP runtime) is loaded in the worker.

Tasks (all take the CURRENT model `vp_full`, full grid incl. the nbl absorbing layers):

    model_data   - receiver data of a velocity model for one shot
    misfit_shot  - 0.5*||d_obs - d_syn||^2 for one shot (backtracking line search)
    wf1_shot     - WORKFLOW 1: residual, numerator/denominator of alpha, objective
    wf2_shot     - WORKFLOW 2: extended source, extended wavefield, grad / grad2

The operators below are the forward_operator / adjoint_operator / GradientOperator of
the reference notebook. The only change is that WF1's forward solve no longer keeps the
whole wavefield in memory (`save_w=False`): it only needs the receiver data.
"""
import os
import gc
import ctypes
import ctypes.util
import numpy as np

_S = {}   # per-process state, filled by init_worker()


def _patch_libc_allocator():
    """Same libc/posix_memalign workaround as the notebook's setup cell --
    each worker is a fresh interpreter, so it must be re-applied here."""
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


def make_physical_domain(nbl):
    """Physical-domain SubDomain ('phys'), built by a function instead of a
    `class` statement -- same subdomain as in the notebook's model cell."""
    import types
    from devito import SubDomain

    def define(self, dimensions):
        x, z = dimensions
        return {x: ('middle', nbl, nbl), z: ('middle', nbl, nbl)}

    def _body(ns):
        ns['name'] = 'phys'
        ns['define'] = define

    return types.new_class('PhysicalDomain', (SubDomain,), exec_body=_body)()


# ----------------------------------------------------------------------------
# Worker start-up
# ----------------------------------------------------------------------------
def init_worker(cfg):
    os.environ['OMP_NUM_THREADS'] = str(cfg['omp_threads'])
    os.environ['DEVITO_LOGGING'] = 'ERROR'
    _patch_libc_allocator()

    from devito import configuration
    configuration['log-level'] = 'ERROR'
    configuration['opt-options']['par-nested'] = 10**6  # disable nested OpenMP (Devito bug: invalid/racy code in sparse src/rec loops)
    if cfg.get('devito_language'):
        configuration['language'] = cfg['devito_language']

    from examples.seismic import Model, AcquisitionGeometry
    from examples.seismic.acoustic import AcousticWaveSolver

    nbl = cfg['nbl']
    phys = make_physical_domain(nbl)

    # Two models, mirroring the notebook exactly:
    #  - ref_model: built from the TRUE velocity and never modified. The geometry and the
    #    solver are built on it (as the notebook builds them on true_model), so
    #    geometry.dt, nt and solver.dt stay fixed. AcousticWaveSolver.dt is
    #    model.critical_dt, which Devito recomputes from max(vp) on every call, so the
    #    solver must NOT sit on the model whose vp we overwrite.
    #  - model: the working model (the notebook's `model`/start_model); its vp is
    #    overwritten with the current inversion model at the start of every task.
    ref_model = Model(vp=cfg['vp_true'], origin=cfg['origin'], shape=cfg['shape'],
                      spacing=cfg['spacing'], nbl=nbl, space_order=4,
                      subdomains=(phys,), bcs='damp')
    model = Model(vp=cfg['vp_start'], origin=cfg['origin'], shape=cfg['shape'],
                  spacing=cfg['spacing'], nbl=nbl, space_order=4,
                  subdomains=(phys,), bcs='damp')
    geometry = AcquisitionGeometry(ref_model, cfg['rec_coordinates'], cfg['src_coordinates'],
                                   cfg['t0'], cfg['tn'], f0=cfg['f0'], src_type='Ricker')
    if geometry.nt != cfg['nt'] or not np.isclose(geometry.dt, cfg['dt']):
        raise RuntimeError(f"Worker time axis (nt={geometry.nt}, dt={geometry.dt}) does not match "
                           f"the notebook (nt={cfg['nt']}, dt={cfg['dt']})")
    solver = AcousticWaveSolver(ref_model, geometry, space_order=4)

    _S.update(ref_model=ref_model, model=model, geometry=geometry, solver=solver, phys=phys, nbl=nbl,
              source_locations=np.asarray(cfg['source_locations']))


def ping(_=None):
    """Cheap task used to start the workers and check their time axis."""
    g = _S['geometry']
    return os.getpid(), int(g.nt), float(g.dt), float(_S['solver'].dt)


# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------
def _set_state(vp_full, ishot):
    """Load the current model (full grid incl. nbl) and move the source to shot `ishot`."""
    _S['model'].vp.data[:] = vp_full
    _S['geometry'].src_positions[0, :] = _S['source_locations'][ishot, :]


def _receiver(name, data=None):
    from examples.seismic import Receiver
    g, m = _S['geometry'], _S['model']
    rec = Receiver(name=name, grid=m.grid, time_range=g.time_axis, coordinates=g.rec_positions)
    if data is not None:
        rec.data[:] = data
    return rec


def _cleanup():
    from devito import clear_cache
    clear_cache()
    gc.collect()


# ----------------------------------------------------------------------------
# Operators (copied from the reference notebook)
# ----------------------------------------------------------------------------
def forward_operator(model, geometry, src_data_flat, src_coords, dt, nt, save_w=True):
    """Forward modelling with a (possibly distributed) source: one point source per row of
    `src_coords`, wavelet = column of `src_data_flat`. Returns the receiver data and the
    wavefield `w` (the full time history if save_w, otherwise a 3-level buffer)."""
    from devito import TimeFunction, Eq, Operator, solve
    from examples.seismic import PointSource

    w = TimeFunction(name='w', grid=model.grid, time_order=2,
                     save=geometry.nt if save_w else None, space_order=model.space_order)
    pde = model.m * w.dt2 - w.laplace + model.damp * w.dt
    stencil = Eq(w.forward, solve(pde, w.forward))

    src_h = PointSource(name='src_h', grid=model.grid, npoint=src_coords.shape[0],
                        time_range=geometry.time_axis, data=src_data_flat,
                        coordinates=src_coords, space_order=4)
    rec_h = geometry.new_rec(name='rec_h', coordinates=geometry.rec.coordinates)

    src_term = src_h.inject(field=w.forward, expr=src_h * dt**2 / model.m)
    rec_term = rec_h.interpolate(expr=w)

    fwd = Operator([stencil] + src_term + rec_term, subs=model.spacing_map, name='fwd')
    fwd(time=nt-2, dt=dt)
    return rec_h.data.copy(), w


def adjoint_operator(model, geometry, residual, dt, nt):
    """Same as the notebook's adjoint_operator(); `dt` is passed in explicitly and
    must be the data time step geometry.dt (NOT model.critical_dt, which changes
    with the current model's max velocity)."""
    from devito import TimeFunction, Eq, Operator, solve
    from examples.seismic import Receiver

    m = model.m
    v = TimeFunction(name='v', grid=model.grid, save=geometry.nt, time_order=2, space_order=4)
    srca = geometry.new_src(name='srca', src_type='None')

    rec_a = Receiver(name='rec_a', grid=model.grid, npoint=geometry.nrec,
                     time_range=geometry.time_axis, coordinates=geometry.rec_positions)
    rec_a.data[:] = residual

    s = model.grid.stepping_dim.spacing
    eqn = [Eq(v.backward, solve(model.m * v.dt2 - v.laplace + model.damp * v.dt.T, v.backward))]
    receivers = rec_a.inject(field=v.backward, expr=rec_a * s**2 / m)
    source_a = srca.interpolate(expr=v)

    adj_op = Operator(eqn + receivers + source_a, subs=model.spacing_map, name='Adjoint')
    adj_op(time=nt-2, dt=dt)
    return v


def GradientOperator(model, rec, u, v, grad, grad_s, dt):
    from devito import Eq, Inc, Operator, solve
    m = model.m
    phys = _S['phys']
    eqn = [Eq(v.backward, solve(model.m * v.dt2 - v.laplace + model.damp * v.dt.T, v.backward))]
    gradient_update = Inc(grad, -(u.dt2 * v), subdomain=phys)
    stability = Inc(grad_s, (u.dt2 * u.dt2), subdomain=phys)
    receivers = rec.inject(field=v.backward, expr=rec * dt**2 / m)
    return Operator(eqn + receivers + [gradient_update] + [stability],
                    subs=model.spacing_map, name='Gradient')


# ----------------------------------------------------------------------------
# Per-shot tasks
# ----------------------------------------------------------------------------
def model_data(vp_full, ishot):
    """Receiver data for velocity model `vp_full` and shot `ishot` (cell 'forward modeling')."""
    _set_state(vp_full, ishot)
    rec, _, _ = _S['solver'].forward(vp=_S['model'].vp)
    out = np.array(rec.data)
    del rec
    _cleanup()
    return out


def misfit_shot(vp_full, ishot, d_obs):
    """0.5*||d_obs - d_syn||^2 for one shot (used by the backtracking line search)."""
    _set_state(vp_full, ishot)
    d_syn = _receiver('d_syn')
    _S['solver'].forward(vp=_S['model'].vp, rec=d_syn)
    res = d_obs - d_syn.data[:]
    val = float(0.5 * np.sum(res**2))
    del d_syn, res
    _cleanup()
    return val


def wf1_shot(vp_full, ishot, d_obs, adj_dt, coarse_coords, step_x, step_z):
    """WORKFLOW 1 for one shot: residual, alpha numerator/denominator, objective."""
    from devito import norm
    model, geometry, solver = _S['model'], _S['geometry'], _S['solver']
    nt = geometry.nt
    _set_state(vp_full, ishot)

    d_obs_r = _receiver('d_obs', d_obs)
    d_syn = _receiver('d_syn')
    residual = _receiver('residual')

    solver.forward(vp=model.vp, rec=d_syn)
    residual.data[:] = d_obs_r.data[:] - d_syn.data[:]
    obj = 0.5 * norm(residual)**2
    residual_data = np.array(residual.data, dtype=np.float64)

    v = adjoint_operator(model, geometry, residual.data[:], adj_dt, nt)
    adj_data = v.data[:]
    adj_data_coarse = adj_data[:, ::step_x, ::step_z]
    adj_data_coarse_flat = adj_data_coarse.reshape(adj_data_coarse.shape[0], -1)

    q_k, w = forward_operator(model, geometry, adj_data_coarse_flat, coarse_coords,
                              geometry.dt, nt, save_w=False)
    del w, v, adj_data, adj_data_coarse, adj_data_coarse_flat

    q_k_flat = q_k.flatten()
    red_res_flat = residual.data.flatten()
    numerator = np.sum(q_k_flat * red_res_flat)
    denominator = np.dot(q_k_flat, q_k_flat)

    del q_k, d_obs_r, d_syn, residual
    _cleanup()
    return residual_data, float(numerator), float(denominator), float(obj)


def wf2_shot(vp_full, ishot, ext_res, ext_res_in, adj_dt, coarse_coords, step_x, step_z):
    """WORKFLOW 2 for one shot: returns this shot's contribution to grad and grad2
    (full grid incl. nbl; the gradient operator only writes the 'phys' subdomain)."""
    from devito import Function, TimeFunction
    model, geometry = _S['model'], _S['geometry']
    nt, dt = geometry.nt, geometry.dt
    _set_state(vp_full, ishot)

    ext_residual = _receiver('ext_residual', ext_res)
    ext_residual_in = _receiver('ext_residual_in', ext_res_in)

    ext_source = adjoint_operator(model, geometry, ext_residual.data, adj_dt, nt)

    ox, oy = model.grid.origin
    dx, dy = model.grid.spacing
    sx_phys, sy_phys = _S['source_locations'][ishot]
    sx_idx = int(round((sx_phys - ox) / dx))
    sy_idx = int(round((sy_phys - oy) / dy))

    new_src = ext_source.data.copy()
    del ext_source                      # free the adjoint wavefield right away
    new_src[:, sx_idx, sy_idx] += geometry.src.data[:, 0]

    new_src_coarse = new_src[:, ::step_x, ::step_z]
    new_src_coarse_flat = new_src_coarse.reshape(new_src_coarse.shape[0], -1)

    _, ext_field = forward_operator(model, geometry, new_src_coarse_flat, coarse_coords, dt, nt)
    del new_src, new_src_coarse, new_src_coarse_flat

    grad = Function(name='grad', grid=model.grid)
    grad2 = Function(name='grad2', grid=model.grid)
    v_shot = TimeFunction(name='v', grid=model.grid, save=geometry.nt, time_order=2, space_order=4)

    grad_op = GradientOperator(model, ext_residual_in, ext_field, v_shot, grad, grad2, dt)
    grad_op(time=nt-2, dt=dt)

    g1 = np.array(grad.data)
    g2 = np.array(grad2.data)
    del grad, grad2, v_shot, ext_field, ext_residual, ext_residual_in, grad_op
    _cleanup()
    return g1, g2

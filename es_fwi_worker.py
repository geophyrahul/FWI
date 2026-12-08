"""
Worker module for shot-level parallelization of the Extended-Source FWI
notebook (Marmousi_ES_FWI.ipynb).

Each worker process builds its own Devito Model / AcquisitionGeometry /
AcousticWaveSolver exactly once, in `init_worker` (run automatically at
pool start-up). After that, every task call only exchanges the small,
per-call pieces that actually change: a shot index, the current `vp`
array, and -- for the gradient pass -- that shot's extended residual and
running `delta_d` memory. Large *static* data (`d_obs`, source wavelet,
coordinates) is sent once, at worker start-up, via `initargs` -- not on
every call.

Must be used with a 'spawn' multiprocessing context (see the notebook
cell that creates the pool) so each worker is a clean interpreter that
re-imports Devito and JIT-compiles its own Operators.
"""
import gc
import ctypes
import ctypes.util
import numpy as np

_STATE = {}


def _patch_libc_allocator():
    """Same libc/posix_memalign workaround as the main notebook's setup
    cell -- each worker is a fresh interpreter, so it must be re-applied
    here too."""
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


def init_worker(shape, origin, spacing, nbl, space_order, vp_init,
                 rec_coordinates, source_locations, t0, tn, f0, src_type,
                 wav_data, coarse_coords_nbl, step_x, step_z, d_obs=None):
    """Pool initializer -- runs once per worker process."""
    _patch_libc_allocator()

    from devito import configuration, SubDomain
    configuration['log-level'] = 'WARNING'
    configuration['opt-options']['par-nested'] = 10**6  # disable nested OpenMP (Devito bug: invalid/racy code in sparse src/rec loops)
    from examples.seismic import Model, AcquisitionGeometry, Receiver, PointSource
    from examples.seismic.acoustic import AcousticWaveSolver

    class PhysicalDomain(SubDomain):
        name = 'phys'

        def define(self, dimensions):
            x, z = dimensions
            return {x: ('middle', nbl, nbl), z: ('middle', nbl, nbl)}

    phys = PhysicalDomain()

    # Use the REAL vp_true here (not a constant placeholder) so this model's
    # critical_dt -- and therefore geometry.nt/dt below -- exactly matches the
    # main notebook's geometry (built from true_model). A placeholder velocity
    # gives a different critical_dt and a mismatched nt.
    vp_init_arr = np.asarray(vp_init, dtype=np.float32)
    model = Model(vp=vp_init_arr, origin=origin, shape=shape, spacing=spacing,
                  nbl=nbl, space_order=space_order, subdomains=(phys,), bcs='damp')

    geometry = AcquisitionGeometry(model, rec_coordinates, source_locations[0:1],
                                    t0, tn, f0=f0, src_type=src_type)
    geometry.src.data[:] = wav_data[:, None]

    solver = AcousticWaveSolver(model, geometry, space_order=space_order)

    _STATE.update(dict(
        model=model, geometry=geometry, solver=solver, phys=phys,
        source_locations=source_locations, rec_coordinates=rec_coordinates,
        coarse_coords_nbl=coarse_coords_nbl, step_x=step_x, step_z=step_z,
        nbl=nbl, space_order=space_order, d_obs=d_obs,
        Receiver=Receiver, PointSource=PointSource,
    ))


def _forward_operator(model, geometry, adj_data_coarse_flat, coarse_coords, dt, nt):
    """Same algorithm as the notebook's `forward_operator` cell."""
    from devito import solve, Operator, TimeFunction, Eq
    PointSource = _STATE['PointSource']

    w = TimeFunction(name='w', grid=model.grid, time_order=2,
                      save=geometry.nt, space_order=model.space_order)
    pde = model.m * w.dt2 - w.laplace + model.damp * w.dt
    stencil = Eq(w.forward, solve(pde, w.forward))

    src_h = PointSource(name='src_h', grid=model.grid,
                         npoint=coarse_coords.shape[0], time_range=geometry.time_axis,
                         data=adj_data_coarse_flat, coordinates=coarse_coords, space_order=4)
    rec_h = geometry.new_rec(name='rec_h', coordinates=geometry.rec.coordinates)

    src_term = src_h.inject(field=w.forward, expr=src_h * dt ** 2 / model.m)
    rec_term = rec_h.interpolate(expr=w)

    fwd = Operator([stencil] + src_term + rec_term, subs=model.spacing_map, name='fwd')
    fwd(time=nt - 2, dt=dt)
    return rec_h.data.copy(), w


def _adjoint_operator(model, geometry, residual, rec_coordinates, nrecs, time_range, nbl, nt):
    """Same algorithm as the notebook's `adjoint_operator` cell."""
    from devito import solve, Operator, TimeFunction, Eq
    Receiver = _STATE['Receiver']

    m = model.m
    dt = model.critical_dt

    v = TimeFunction(name='v', grid=model.grid, save=geometry.nt, time_order=2, space_order=4)
    srca = geometry.new_src(name='srca', src_type='None')
    rec_a = Receiver(name='rec_a', grid=model.grid, npoint=nrecs,
                      time_range=time_range, coordinates=rec_coordinates)
    rec_a.data[:] = residual

    s = model.grid.stepping_dim.spacing
    eqn = [Eq(v.backward, solve(model.m * v.dt2 - v.laplace + model.damp * v.dt.T, v.backward))]
    receivers = rec_a.inject(field=v.backward, expr=rec_a * s ** 2 / m)
    source_a = srca.interpolate(expr=v)

    adj_op = Operator(eqn + receivers + source_a, subs=model.spacing_map, name='Adjoint')
    adj_op(time=nt - 2, dt=dt)
    return v


def _gradient_operator(model, rec, u, v, grad, grad2, dt):
    """Same algorithm as the notebook's `GradientOperator` cell."""
    from devito import solve, Eq, Inc, Operator
    phys = _STATE['phys']
    m = model.m
    eqn = [Eq(v.backward, solve(model.m * v.dt2 - v.laplace + model.damp * v.dt.T, v.backward))]
    gradient_update = Inc(grad, -(u.dt2 * v), subdomain=phys)
    stability = Inc(grad2, (u.dt2 * u.dt2), subdomain=phys)
    receivers = rec.inject(field=v.backward, expr=rec * dt ** 2 / m)
    return Operator(eqn + receivers + [gradient_update] + [stability],
                     subs=model.spacing_map, name='Gradient')


def forward_shot(shot_idx, vp_array):
    """Plain forward model for one shot -- used to build d_obs / d_syn in
    parallel. `vp_array` is the physical-domain velocity (no nbl padding).
    Returns (shot_idx, rec_data)."""
    st = _STATE
    model, geometry, solver = st['model'], st['geometry'], st['solver']
    Receiver = st['Receiver']

    model.update('vp', vp_array)
    geometry.src_positions[0, :] = st['source_locations'][shot_idx, :]

    rec = Receiver(name="d_syn", grid=model.grid, time_range=geometry.time_axis,
                    coordinates=geometry.rec_positions)
    solver.forward(vp=model.vp, rec=rec)
    data = np.array(rec.data[:], dtype=np.float32)
    gc.collect()
    return shot_idx, data


def alpha_pass_shot(shot_idx, vp_array, dt, nt):
    """Step 1 of one ES-FWI outer iteration, for one shot: forward model,
    residual against the (worker-resident) d_obs, adjoint solve, dense-source
    re-forward, and this shot's alpha numerator/denominator contribution.
    Returns (shot_idx, numerator, denominator, residual, objective_i)."""
    st = _STATE
    model, geometry = st['model'], st['geometry']
    Receiver = st['Receiver']
    d_obs = st['d_obs']
    nrecs = len(st['rec_coordinates'])

    model.update('vp', vp_array)
    geometry.src_positions[0, :] = st['source_locations'][shot_idx, :]

    d_syn_rec = Receiver(name="d_syn", grid=model.grid, time_range=geometry.time_axis,
                          coordinates=geometry.rec_positions)
    st['solver'].forward(vp=model.vp, rec=d_syn_rec)

    residual = d_obs[shot_idx].astype(np.float64) - np.array(d_syn_rec.data[:], dtype=np.float64)
    objective_i = 0.5 * float(np.sum(residual ** 2))

    v = _adjoint_operator(model, geometry, residual, st['rec_coordinates'], nrecs,
                           geometry.time_axis, st['nbl'], nt)
    adj_data = v.data[:]
    adj_data_coarse = adj_data[:, ::st['step_x'], ::st['step_z']]
    adj_data_coarse_flat = adj_data_coarse.reshape(adj_data_coarse.shape[0], -1)

    q_i, _ = _forward_operator(model, geometry, adj_data_coarse_flat,
                                st['coarse_coords_nbl'], dt, nt)

    q_flat = q_i.flatten()
    r_flat = residual.flatten()
    numerator = float(np.sum(q_flat * r_flat))
    denominator = float(np.dot(q_flat, q_flat))

    gc.collect()
    return shot_idx, numerator, denominator, residual.astype(np.float32), objective_i


def gradient_pass_shot(shot_idx, vp_array, extended_residual, delta_d_i, iter_idx, dt, nt):
    """Step 2 of one ES-FWI outer iteration, for one shot: build the
    extended source, propagate it, cross-correlate against a fresh adjoint
    field, and return this shot's (grad, grad2) contribution plus the
    updated `delta_d` memory term.
    Returns (shot_idx, grad_i, grad2_i, new_delta_d_i)."""
    st = _STATE
    model, geometry = st['model'], st['geometry']
    Receiver = st['Receiver']
    from devito import Function, TimeFunction

    nrecs = len(st['rec_coordinates'])
    ox, oy = model.grid.origin
    dx_grid, dy_grid = model.grid.spacing

    model.update('vp', vp_array)
    geometry.src_positions[0, :] = st['source_locations'][shot_idx, :]

    ext_residual_rec = Receiver(name="ext_residual", grid=model.grid,
                                 time_range=geometry.time_axis, coordinates=geometry.rec_positions)
    ext_residual_rec.data[:] = extended_residual

    ext_source = _adjoint_operator(model, geometry, ext_residual_rec.data,
                                    st['rec_coordinates'], nrecs, geometry.time_axis,
                                    st['nbl'], nt)

    sx_phys, sy_phys = st['source_locations'][shot_idx]
    sx_idx = int(round((sx_phys - ox) / dx_grid))
    sy_idx = int(round((sy_phys - oy) / dy_grid))

    new_src = ext_source.data.copy()
    new_src[:, sx_idx, sy_idx] += geometry.src.data[:, 0]
    new_src_coarse = new_src[:, ::st['step_x'], ::st['step_z']]
    new_src_coarse_flat = new_src_coarse.reshape(new_src_coarse.shape[0], -1)

    _, ext_field = _forward_operator(model, geometry, new_src_coarse_flat,
                                      st['coarse_coords_nbl'], dt, nt)

    factor_x = (iter_idx + 1) / (iter_idx + 3)
    ext_residual_in = Receiver(name="ext_residual_in", grid=model.grid,
                                time_range=geometry.time_axis, coordinates=geometry.rec_positions)
    ext_residual_in.data[:] = delta_d_i + ext_residual_rec.data[:]
    new_delta_d_i = (delta_d_i + ext_residual_rec.data[:]) * factor_x

    grad = Function(name="grad", grid=model.grid)
    grad2 = Function(name="grad2", grid=model.grid)
    v_shot = TimeFunction(name="v", grid=model.grid, save=geometry.nt, time_order=2, space_order=4)

    grad_op = _gradient_operator(model, ext_residual_in, ext_field, v_shot, grad, grad2, dt)
    grad_op(time=nt - 2, dt=dt)

    grad_i = np.array(grad.data[:], dtype=np.float64)
    grad2_i = np.array(grad2.data[:], dtype=np.float64)

    gc.collect()
    return shot_idx, grad_i, grad2_i, new_delta_d_i.astype(np.float32)

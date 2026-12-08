"""Container class for differentiable FEM structural analysis of stellarator coils.

Takes base-coil DOFs, currents, and support parameters; applies stellarator
symmetry; assembles Lorentz body forces and Winkler spring BCs; and returns
differentiable scalar structural metrics via :meth:`CoilFEM.objective`.
Calling ``jax.grad`` on :meth:`objective` triggers exactly one adjoint FEM
solve per base coil regardless of metric count.
"""

from __future__ import annotations

import functools
import logging
import os

import meshio
import numpy as np
import numpy as onp
import jax
import jax.numpy as jnp

from .geo import (
    CurveXYZFourierJAX,
    make_framed_curve,
    apply_symmetries_to_gammas,
    apply_symmetries_to_gammadashs,
    apply_symmetries_to_currents,
)
from .meshing import FramedCurveMesh
from .magnetic import biot_savart, B_self_quadrature, lorentz_body_force

from .problems import recompute_fe_geometry
from .pipelines import ElasticPipeline, ThermoElasticPipeline
from .coupling import (
    Support,
    solve_uncoupled, solve_staggered, solve_monolithic,
    MonolithicStatic, build_monolithic_static,
)
from .metrics import (
    max_von_mises_hard,
    max_von_mises_lse,
    l2_von_mises,
    mean_von_mises_volume_weighted,
    total_strain_energy,
    sq_max_von_mises_lse,
)

# ============================================================================
# Metric registry
# ============================================================================

# A registry of all metrics implemented for CoilFEM.objective.
_METRIC_REGISTRY = {
    'max_von_mises':     max_von_mises_hard,
    'max_von_mises_lse': max_von_mises_lse,
    'sq_max_von_mises_lse': sq_max_von_mises_lse,
    'mean_von_mises':    mean_von_mises_volume_weighted,
    'l2_von_mises':      l2_von_mises,
    'strain_energy':     total_strain_energy,
}
# Metrics that already represent a peak (max) stress per coil.  These are
# reduced across base coils with ``max`` rather than ``sum`` in ``objective``,
# so the result is the worst-coil peak instead of a coil total. Other metrics
# are reduced by adding the per-coil values.
_METRIC_REGISTRY_MAX = frozenset({
    'max_von_mises', 'max_von_mises_lse', 'sq_max_von_mises_lse',
})

def _build_metric_fn(name: str):
    """Return ``(problem, sol_list, lam, mu) -> scalar`` for the given name."""
    if name not in _METRIC_REGISTRY:
        raise ValueError(
            f"Unknown metric '{name}'. Available: {sorted(_METRIC_REGISTRY)}"
        )
    return _METRIC_REGISTRY[name]


# ============================================================================
# Input validation helpers
# ============================================================================

def _broadcast_mesh_opts(mesh_options, n_base: int) -> list[dict]:
    """Return a list of n_base dicts, broadcasting a single dict if needed."""
    if isinstance(mesh_options, dict):
        opts = [mesh_options] * n_base
    elif isinstance(mesh_options, (list, tuple)):
        opts = list(mesh_options)
        if len(opts) == 1:
            opts = opts * n_base
        if len(opts) != n_base:
            raise ValueError(
                f"mesh_options length ({len(opts)}) must be 1 or {n_base}."
            )
    else:
        raise TypeError(f"mesh_options must be dict or list, got {type(mesh_options)}.")

    for i, opt in enumerate(opts):
        shape = opt.get('shape')
        if shape not in ('rect', 'disk'):
            raise ValueError(
                f"mesh_options[{i}]['shape'] must be 'rect' or 'disk', got {shape!r}."
            )
        if shape == 'rect' and ('w1' not in opt or 'w2' not in opt):
            raise ValueError(
                f"mesh_options[{i}] with shape='rect' requires 'w1' and 'w2'."
            )
        if shape == 'disk' and 'radius' not in opt:
            raise ValueError(
                f"mesh_options[{i}] with shape='disk' requires 'radius'."
            )
    return opts


_VALID_SOLVERS = {'umfpack', 'petsc', 'jax', 'cudss'}


def _broadcast_problem_options(problem_options: dict | None) -> dict:
    """Validate and fill defaults for ``problem_options``.

    Parameters
    ----------
    problem_options : dict or None

    Returns
    -------
    dict with at least keys ``'solver'``, ``'adjoint_solver'``, ``'remat_bs'``.

    Recognised solver names
    -----------------------
    ``'umfpack'`` (default), ``'petsc'``, ``'jax'``, ``'cudss'``.

    For the ``'cudss'`` GPU path, additional keys are accepted:

    * ``'cudss_device_id'`` : int, default 0 — GPU device index.
    * ``'cudss_mtype_id'``  : int, optional override — cuDSS matrix type
      (0=general, 1=symmetric, 3=SPD); derived automatically from
      ``problem.matrix_symmetry``; override emits ``UserWarning``.

    Other keys
    ----------
    * ``'remat_bs'`` : bool, default True — checkpoint the Biot–Savart
      per-source scan body (see :func:`~coil_fem.magnetic.biot_savart`).
    """
    opts = dict(problem_options) if problem_options else {}
    opts.setdefault('solver', 'umfpack')
    opts.setdefault('adjoint_solver', 'umfpack')
    opts.setdefault('remat_bs', True)

    for key in ('solver', 'adjoint_solver'):
        val = opts[key]
        if val not in _VALID_SOLVERS:
            raise ValueError(
                f"problem_options['{key}'] = {val!r} is not recognised. "
                f"Valid choices: {sorted(_VALID_SOLVERS)}"
            )
    return opts


_VALID_COUPLING = {'staggered', 'monolithic'}


# ============================================================================
# CoilFEM container
# ============================================================================

class CoilFEM:
    """Differentiable FEM structural analysis container for a stellarator coil set.

    Builds the full pipeline from base-coil geometry (DOFs + currents + support
    parameters) to per-metric structural objectives.  :meth:`objective` is
    differentiable via ``jax.grad`` w.r.t. all three argument groups.  Winkler
    spring BC weights are computed by the :class:`~coil_fem.coupling.Support`
    object passed as ``support``.

    Parameters
    ----------
    base_curves_jax : list[CurveXYZFourierJAX]
        Base coils before symmetry expansion.
    base_currents_jax : jax.Array, shape ``(n_base,)``
        Currents for the base coils [A].
    nfp : int
        Number of field periods.
    stellsym : bool
        Whether to apply stellarator symmetry.
    mesh_options : dict or list[dict]
        Per-coil meshing options.  Required keys:

        * ``'shape'`` : ``'rect'`` or ``'disk'``
        * ``'w1'``, ``'w2'`` (rect) or ``'radius'`` (disk)

        Optional keys:

        * ``'frame'`` : ``'rmf'`` (default) or ``'centroid'``
        * ``'mesh_type'`` : ``'TET4'`` (default)
        * ``'n_grid_1'``, ``'n_grid_2'`` (rect) or ``'n_center'``, ``'n_radial'`` (disk)
        * ``'aspect_ratio'`` : target element aspect ratio (default 1.0)
        * ``'rounding_subdivision'`` : int (default 1) — elements per corner
          edge at the rounded corners (rounding only).
        * ``'g_meshing'`` : float (default 0.5) — element-size gradation away
          from the rounded corners (rounding only).

        If ``'n_grid_1'`` and ``'n_grid_2'`` are not provided, the mesh resolution
        is automatically computed based on the aspect ratio and the total length
        of the initial coil.  This is done once at construction; the topology is
        then fixed for the rest of the optimisation run.

        A single dict is broadcast to all base coils.
    support : Support
        Support model owning the grounded-clamp modulus (``k_clamp``) and,
        for coupled subclasses, the beam-attachment modulus
        (``k_attachment``).  Provides Winkler weights per surface point
        (quadrature points during solves) via
        :meth:`~coil_fem.coupling.Support.compute_weights` and combines them
        into a stiffness via :meth:`~coil_fem.coupling.Support.stiffness`.
    gravity_options : dict or None
        If provided, enables a uniform gravitational body force ``ρ·g``.  May
        contain ``'g_vec'`` (default ``(0, 0, -9.80665)``).  The mass density
        ``ρ`` is taken per material from ``winding_pack_options`` and, when
        present, ``casing_options``.
    winding_pack_options : dict
        Elastic and thermal material parameters of the winding pack.  Keys:

        * ``'E'`` : float [Pa] — Young's modulus.
        * ``'nu'`` : float — Poisson ratio.
        * ``'density'`` : float [kg/m³] — mass density.
        * ``'itc'`` : float, optional — isotropic integral thermal contraction
          ``ΔL/L`` on cooldown (positive, dimensionless).  Applied as the
          eigenstrain ``ε_th = −itc · I``.  Not a differentiable DOF.
        * ``'r_rounding'``, ``'n_rounding'`` : float [m] and int >= 1,
          optional — round the corners of a rectangular winding pack.  Each
          corner gets ``n_rounding`` new edges tangent to a circle of radius
          ``r_rounding`` (``n_rounding = 1`` is a chamfer with two 135°
          corners), and the cross-section is meshed adaptively with gmsh:
          element size ``h_max = min(aspect_ratio · Δs, min(w1, w2)/2)`` in
          the core and ``s / rounding_subdivision`` at the corners, with
          ``s`` the corner-edge length; ``n_grid_1``/``n_grid_2`` are
          rejected.  Give both or neither (default: sharp corners,
          structured mesh).
    casing_options : dict or None
        Same keys as ``winding_pack_options``, plus ``'thickness'`` [m].
        When given, a current-free casing of that thickness is added outside
        a rectangular winding pack.  ``None`` (default) is no casing.

    problem_options : dict or None
        Numerical solver parameters.  Keys:

        * ``'solver'`` : ``'umfpack'`` (default).
        * ``'adjoint_solver'`` : ``'umfpack'`` (default).
        * ``'remat_bs'`` : bool (default True) — checkpoint Biot–Savart
          scan body to cut reverse-mode peak memory.

    physics_options : dict or None
        Physics selection.  Key ``'type'`` is ``'elastic'`` (default) or
        ``'thermoelastic'`` (stub, not yet implemented).
    coupling : str
        Coil-support coupling scheme for coupled supports: ``'monolithic'``
        (default; requires ``solver='cudss'``) or ``'staggered'`` (retired;
        raises at solve time).
    verbose : int
        Logging verbosity (0 = silent, 1 = INFO, 2 = DEBUG).

    Notes
    -----
    ``__init__`` builds ``LinearElasticity3D`` problems from the **initial**
    curve geometry.  Mesh topology is fixed at construction.

    ``CoilFEM`` is intentionally **not** a registered JAX pytree; it is a
    stateful container captured by closure.  Only the DOF arrays passed to
    :meth:`objective` participate in autodiff.
    """

    def __init__(
        self,
        base_curves_jax: list[CurveXYZFourierJAX],
        base_currents_jax: jax.Array,
        nfp: int,
        stellsym: bool,
        mesh_options: dict | list[dict],
        support: Support,
        gravity_options: dict | None = None,
        winding_pack_options: dict | None = None,
        casing_options: dict | None = None,
        problem_options: dict | None = None,
        physics_options: dict | None = None,
        coupling: str = 'monolithic',
        verbose: int = 0,
    ):
        self.verbose = verbose
        self._set_jaxfem_log_level()
        self.support = support

        if coupling not in _VALID_COUPLING:
            raise ValueError(
                f"coupling={coupling!r} is not recognised. "
                f"Valid choices: {sorted(_VALID_COUPLING)}"
            )
        self.coupling = coupling

        # ============================================================================
        # 1. Validate and normalise inputs
        # ============================================================================
        self.base_curves_jax = list(base_curves_jax)
        self.base_currents_jax = jnp.asarray(base_currents_jax, dtype=float)
        self.nfp = int(nfp)
        self.stellsym = bool(stellsym)
        self.gravity_options = gravity_options

        n_base = len(self.base_curves_jax)
        self.mesh_opts = _broadcast_mesh_opts(mesh_options, n_base)
        self.problem_options = _broadcast_problem_options(problem_options)

        # ============================================================================
        # 2. Material tables (index 0 = winding pack, 1 = casing)
        # ============================================================================
        wp = dict(winding_pack_options)
        r_round, n_round = wp.pop('r_rounding', None), wp.pop('n_rounding', None)
        rounding = None
        if (r_round is None) != (n_round is None):
            raise ValueError(
                "winding_pack_options: r_rounding and n_rounding must be given together."
            )
        if r_round is not None:
            if any(opt['shape'] != 'rect' for opt in self.mesh_opts):
                raise NotImplementedError("r_rounding/n_rounding require shape='rect'.")
            if int(n_round) != n_round or n_round < 1:
                raise ValueError(f"n_rounding must be an integer >= 1, got {n_round}.")
            if r_round <= 0.0:
                raise ValueError(f"r_rounding must be > 0, got {r_round}.")
            rounding = (float(r_round), int(n_round))
        materials = [{**wp, 'current_weight': 1.0}]
        casing_thickness = None
        if casing_options is not None:
            if any(opt['shape'] != 'rect' for opt in self.mesh_opts):
                raise NotImplementedError("casing_options requires shape='rect'.")
            casing_thickness = float(casing_options['thickness'])
            if casing_thickness <= 0.0:
                raise ValueError("casing_options['thickness'] must be > 0.")
            casing = {k: v for k, v in casing_options.items() if k != 'thickness'}
            materials.append({**casing, 'current_weight': 0.0})
        for i, m in enumerate(materials):
            missing = {'E', 'nu', 'density'} - m.keys()
            if missing:
                raise ValueError(f"material {i} missing keys {sorted(missing)}.")
        self.materials = materials

        # ============================================================================
        # 3+4. Build per-coil pipelines (mesh + problem + fwd_pred)
        # ============================================================================
        # Pipelines replace the separate self.meshes / self._problems /
        # self._fwd_preds / self._surface_node_indices lists.  The mesh is
        # built inside ElasticPipeline so topology and problem stay co-located.
        grav_vec = np.array(
            self.gravity_options.get('g_vec', (0.0, 0.0, -9.80665))
            if self.gravity_options else (0.0, 0.0, 0.0)
        )
        _physics_type = (physics_options or {}).get('type', 'elastic')
        _valid_physics = {'elastic', 'thermoelastic'}
        if _physics_type not in _valid_physics:
            raise ValueError(
                f"physics_options['type'] = {_physics_type!r} is not recognised. "
                f"Valid choices: {sorted(_valid_physics)}"
            )

        self.pipelines: list[ElasticPipeline] = []
        for curve, opt in zip(self.base_curves_jax, self.mesh_opts):
            frame_type = opt.get('frame', 'rmf')
            mesh_type  = opt.get('mesh_type', 'TET4')
            fc   = make_framed_curve(curve, frame_type)
            mesh = FramedCurveMesh.from_options(
                fc, opt, mesh_type, casing_thickness=casing_thickness,
                rounding=rounding,
            )

            pipeline_cls = (
                ThermoElasticPipeline if _physics_type == 'thermoelastic'
                else ElasticPipeline
            )
            self.pipelines.append(
                pipeline_cls(
                    mesh, self.materials, tuple(grav_vec), self.problem_options,
                )
            )

        # Coil pipelines for the SupportBeams attachment-centroid stations / L_eff.
        if hasattr(self.support, 'bind_coil_meshes'):
            self.support.bind_coil_meshes(self.pipelines)

        # Monolithic CSR / solver bundle: host-side, once, before any jax.jit.
        self.monolithic_static: MonolithicStatic | None = (
            build_monolithic_static(
                self.pipelines,
                self.support,
                self.problem_options.get('solver', 'umfpack'),
                self.problem_options,
                tuple(c.quadpoints for c in self.base_curves_jax),
                tuple(c.order for c in self.base_curves_jax),
            )
            if self.support.is_coupled and self.coupling == 'monolithic'
            else None
        )

        # ============================================================================
        # Per-coil JIT body force functions
        # ============================================================================
        # Binding coil_idx statically via functools.partial lets JAX resolve
        # self.meshes[i], self.pipelines[i], and the cross-section branch at
        # trace time, turning _body_force_at_quads into a pure traced function
        # of (dofs_i, pts_i, all_gammas, all_gammadashs, all_currents).
        self._jit_body_force_fns = [
            jax.jit(functools.partial(self._body_force_at_quads, i))
            for i in range(len(self.base_curves_jax))
        ]

        # ============================================================================
        # Per-coil JIT recompute_fe_geometry
        # ============================================================================
        # recompute_fe_geometry is called twice per coil per objective
        # evaluation (once in _body_force_at_quads, once in the metrics loop).
        # Closing over the static problem fields eliminates re-tracing when
        # called eagerly (CPU path); on the cuDSS path the outer JIT subsumes
        # this automatically.
        def _make_fe_geom_fn(cells, sg_ref, sv, qw):
            return jax.jit(lambda pts: recompute_fe_geometry(pts, cells, sg_ref, sv, qw))

        self._jit_fe_geom_fns = [
            _make_fe_geom_fn(
                p.problem._cells_jnp, p.problem._sg_ref,
                p.problem._sv, p.problem._qw,
            )
            for p in self.pipelines
        ]

    # ============================================================================
    # Logging verbosity
    # ============================================================================

    def _set_jaxfem_log_level(self):
        """Set the ``jax_fem`` logger level from :attr:`verbose`.

        * ``verbose == 0`` — ``WARNING`` (silent).
        * ``verbose == 1`` — ``INFO``.
        * ``verbose >= 2`` — ``DEBUG``.
        """
        level = {0: logging.WARNING, 1: logging.INFO}.get(
            self.verbose, logging.DEBUG
        )
        logging.getLogger('jax_fem').setLevel(level)

    # ============================================================================
    # Symmetry expansion
    # ============================================================================

    def _expand_geometry(
        self, base_curves_dofs: list[jax.Array], base_currents_dofs: jax.Array
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        """Evaluate base curves and expand to all symmetry images.

        Returns
        -------
        all_gammas : (n_total, n_quad, 3)
        all_gammadashs : (n_total, n_quad, 3)
        all_currents : (n_total,)
        """
        gs, gds = [], []
        for c in self.curves_from_dofs(base_curves_dofs):
            gs.append(c.gamma())
            gds.append(c.gammadash())
        base_g  = jnp.stack(gs,  axis=0)
        base_gd = jnp.stack(gds, axis=0)

        all_gammas     = apply_symmetries_to_gammas(base_g, self.nfp, self.stellsym)
        all_gammadashs = apply_symmetries_to_gammadashs(base_gd, self.nfp, self.stellsym)
        all_currents   = apply_symmetries_to_currents(
            base_currents_dofs, self.nfp, self.stellsym
        )
        return all_gammas, all_gammadashs, all_currents

    # ============================================================================
    # Body-force assembly (topological phi-index assignment, no scipy)
    # ============================================================================

    def _body_force_at_quads(
        self,
        coil_idx: int,
        dofs_i: jax.Array,
        pts_i: jax.Array,
        all_gammas: jax.Array,
        all_gammadashs: jax.Array,
        all_currents: jax.Array,
        pqp: jax.Array | None = None,
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        """Assemble body force and B-fields at FEM quadrature points.

        Parameters
        ----------
        coil_idx : int
        dofs_i : (n_dofs,) traced
        pts_i : (n_nodes, 3) traced — current mesh node positions, passed in
            from the caller to avoid recomputing them twice.
        all_gammas : (n_total, n_quad, 3)
        all_gammadashs : (n_total, n_quad, 3)
        all_currents : (n_total,)
        pqp : (n_cells, n_quads, 3) or None
            Pre-computed physical quadrature points from an earlier call to
            :func:`~coil_fem.problems.recompute_fe_geometry`.  When provided,
            avoids a redundant geometry recompute inside this function.
            ``None`` falls back to computing from ``pts_i``.

        Returns
        -------
        f_vol : (n_cells, n_quads, 3) [N/m³]
            Lorentz + gravity body force at every FEM quadrature point.
        B_self_q : (n_cells, n_quads, 3) [T]
            Self-field at FEM quadrature points.
        B_ext_q : (n_cells, n_quads, 3) [T]
            Mutual field from all other coils at FEM quadrature points.
        """
        mesh = self.meshes[coil_idx]
        prob = self.pipelines[coil_idx].problem
        # A_conductor = w1 * w2 (winding-pack area).  A more general alternative
        # is the cross-section integral of current_weight * dA, which would also
        # cover multiple or partially conducting materials; kept as w1 * w2 for now.
        A_conductor = mesh.cross_section_area
        n_cells = mesh.n_cells
        n_quads = mesh.n_quads
        phi_q   = mesh.phi_quad   # (n_cells, n_quads) — static

        # Rebuild the framed curve (and its underlying curve) from the traced
        # DOFs; ``fc.curve`` is the differentiable centerline.
        fc    = mesh.framed_curve.with_dofs(dofs_i)
        curve = fc.curve
        I     = all_currents[coil_idx]

        # ============================================================================
        # 1. Tangent at FEM quad points (exact Fourier derivative)
        # ============================================================================
        gammadash_q = curve.gamma_eval(phi_q, diff_order=1)  # (n_cells, n_quads, 3)
        t_hat_q = gammadash_q / jnp.linalg.norm(
            gammadash_q, axis=-1, keepdims=True
        )

        # ============================================================================
        # 2. Current density at FEM quad points (uniform current model)
        # ============================================================================
        J_q = (I / A_conductor) * prob.current_weight_q[..., None] * t_hat_q

        # ============================================================================
        # 3. B_self at FEM quad points
        # ============================================================================
        cross_section: dict = {'shape': mesh.shape}
        if mesh.shape == 'rect':
            cross_section['w1'] = mesh.w1
            cross_section['w2'] = mesh.w2
        else:
            cross_section['radius'] = mesh.radius

        # LHA self-field is defined for |u|, |v| <= 1; casing points are clipped
        # to stay finite and are multiplied by J = 0 there.
        B_self_q = B_self_quadrature(
            fc, I, cross_section, phi_q, jnp.clip(mesh.uv_quad, -1.0, 1.0),
        )   # (n_cells, n_quads, 3)

        # ============================================================================
        # 4. B_ext at FEM quad points via Biot-Savart on physical mesh
        # ============================================================================
        if pqp is None:
            prob_i = self.pipelines[coil_idx].problem
            _, _, _, pqp = recompute_fe_geometry(
                pts_i, prob_i._cells_jnp, prob_i._sg_ref, prob_i._sv, prob_i._qw,
            )
        B_ext_q = biot_savart(
            pqp.reshape(-1, 3),
            all_gammas,
            all_gammadashs,
            all_currents.at[coil_idx].set(0.0),
            remat=self.problem_options['remat_bs'],
        ).reshape(n_cells, n_quads, 3)

        # ============================================================================
        # 5. Lorentz body force (+ gravity)
        # ============================================================================
        f_vol = lorentz_body_force(J_q, B_self_q + B_ext_q)

        if self.gravity_options is not None:
            g = jnp.asarray(
                self.gravity_options.get('g_vec', (0.0, 0.0, -9.80665)),
                dtype=float,
            )
            f_vol = f_vol + prob.rho_q[..., None] * g

        return f_vol, B_self_q, B_ext_q

    def curves_from_dofs(self, base_curves_dofs: list) -> list:
        """Build live :class:`~coil_fem.geo.CurveXYZFourierJAX` objects from DOF arrays.

        Parameters
        ----------
        base_curves_dofs : list[jax.Array]
            Per-base-coil DOF arrays; ``base_curves_dofs[i]`` has shape
            matching ``self.base_curves_jax[i].dofs``.

        Returns
        -------
        list[CurveXYZFourierJAX]
            One curve object per base coil, with quadpoints and order taken from
            the reference curves stored at construction.
        """
        return [
            CurveXYZFourierJAX(base.quadpoints, d, base.order)
            for base, d in zip(self.base_curves_jax, base_curves_dofs)
        ]

    # ============================================================================
    # Unified coupled/uncoupled solve helper
    # ============================================================================

    def _solve_all(
        self,
        base_curves_dofs: list[jax.Array],
        all_gammas: jax.Array,
        all_gammadashs: jax.Array,
        all_currents: jax.Array,
        base_support_dofs: dict | None,
    ) -> dict:
        """Run FEM solves for all base coils, dispatching to the correct driver.

        When ``support.is_coupled`` is ``True``, delegates to
        :func:`~coil_fem.coupling.solve_monolithic` (``coupling='staggered'``
        raises ``NotImplementedError``).  Otherwise runs an independent
        per-coil loop.

        Parameters
        ----------
        base_curves_dofs : list[jax.Array]
        all_gammas, all_gammadashs : (n_total, n_quad, 3)
        all_currents : (n_total,)
        base_support_dofs : dict or None

        Returns
        -------
        dict with keys:

        * ``'sol_list_by_coil'`` — list of ``sol_list`` (each a list of arrays),
          one per base coil.
        * ``'pts_by_coil'``     — list of ``(n_nodes, 3)`` mesh points.
        * ``'bf_by_coil'``      — list of body-force arrays.
        * ``'B_self_by_coil'``  — list of ``(n_cells, n_quads, 3)`` self-field arrays.
        * ``'B_ext_by_coil'``   — list of ``(n_cells, n_quads, 3)`` mutual-field arrays.
        * ``'stiffness_by_coil'`` — list of per-quad Winkler stiffness arrays.
        * ``'sg_by_coil'``      — list of ``(n_cells, n_quads, n_nodes_per_cell, 3)``
          shape-function gradients.
        * ``'jxw_by_coil_fe'``  — list of ``(n_cells, n_quads)`` ``JxW`` arrays.
        * ``'u_s'``             — ``(n_support_dofs,)`` support DOF vector, or
          ``None`` for uncoupled solves.
        * ``'diagnostics'``     — driver diagnostics dict (empty if none).
        """
        n_base = len(self.base_curves_jax)

        # Build live CurveXYZFourierJAX objects once (used for weights + drivers).
        curves_jax_list = self.curves_from_dofs(base_curves_dofs)
        pts_by_coil = [
            self.meshes[i].mesh_points_from_dofs(base_curves_dofs[i])
            for i in range(n_base)
        ]

        # When coupled, compute beam geometry once and reuse for *forward*
        # weights + monolithic assemble.  This is a forward-only cache: the
        # custom_vjp constraint in build_monolithic_static's merged_solve must recompute
        # beam_geometry from support DOFs so ∂K/∂φ reaches the adjoint.
        # Do not freeze geom in that VJP as a "memory optimization".
        support_geom = None
        if self.support.is_coupled:
            surface = (
                [p.surface_quad_points(x) for p, x in zip(self.pipelines, pts_by_coil)],
                [p.problem.surface_jxw(x) for p, x in zip(self.pipelines, pts_by_coil)],
            )
            support_geom = self.support.beam_geometry(
                curves_jax_list, base_support_dofs or {}, surface=surface,
            )

        bf_by_coil      = []
        bself_by_coil   = []
        bext_by_coil    = []
        k_by_coil       = []
        sg_by_coil      = []   # shape_grads for objective metric reuse
        jxw_by_coil_fe  = []   # JxW for objective metric reuse
        fe_geom_by_coil = []   # full (sg, jxw, vgj, pqp) for set_params reuse
        for i in range(n_base):
            pts_i = pts_by_coil[i]
            # Compute FE geometry once per coil; thread across body force,
            # set_params, and the objective metrics loop (review item 2d).
            sg_i, jxw_i, vgj_i, pqp_i = self._jit_fe_geom_fns[i](pts_i)
            bf_i, bself_i, bext_i = self._jit_body_force_fns[i](
                base_curves_dofs[i], pts_i,
                all_gammas, all_gammadashs, all_currents,
                pqp_i,
            )
            w_g_i, w_a_i = self._support_weights(
                i, pts_i, curves_jax_list, base_support_dofs,
                geom=support_geom,
            )
            k_i = self.support.stiffness(w_g_i, w_a_i)
            bf_by_coil.append(bf_i)
            bself_by_coil.append(bself_i)
            bext_by_coil.append(bext_i)
            k_by_coil.append(k_i)
            sg_by_coil.append(sg_i)
            jxw_by_coil_fe.append(jxw_i)
            fe_geom_by_coil.append((sg_i, jxw_i, vgj_i, pqp_i))

        driver_params = {
            'mesh_points_by_coil': pts_by_coil,
            'body_force_by_coil':  bf_by_coil,
            'stiffness_by_coil':   k_by_coil,
            'curves_by_coil':      curves_jax_list,
            'support_dofs':        base_support_dofs or {},
            # Pre-computed FE geometry (sg, jxw, vgj, pqp) per coil; passed to
            # pipeline.solve / monolithic assemble → set_params to skip
            # recompute_fe_geometry there.
            'fe_geom_by_coil':     fe_geom_by_coil,
            # Pre-computed beam geometry for the forward assemble only.
            # Adjoint path in merged_solve recomputes beam_geometry.
            'support_geom':        support_geom,
        }

        if self.support.is_coupled:
            if self.coupling == 'monolithic':
                result = solve_monolithic(
                    self.pipelines, self.support, driver_params,
                    self.monolithic_static,
                )
            else:
                result = solve_staggered(
                    self.pipelines, self.support, driver_params
                )
        else:
            result = solve_uncoupled(self.pipelines, self.support, driver_params)

        return {
            'sol_list_by_coil':   result['sol_list_by_coil'],
            'pts_by_coil':        pts_by_coil,
            'bf_by_coil':         bf_by_coil,
            'B_self_by_coil':     bself_by_coil,
            'B_ext_by_coil':      bext_by_coil,
            'stiffness_by_coil':  k_by_coil,
            'sg_by_coil':         sg_by_coil,
            'jxw_by_coil_fe':     jxw_by_coil_fe,
            'u_s':                result['u_s'],
            'diagnostics':        result.get('diagnostics', {}),
        }

    # ============================================================================
    # Public API
    # ============================================================================

    def run(
        self,
        base_curves_dofs: list[jax.Array] | None = None,
        base_currents_dofs: jax.Array | None = None,
        base_support_dofs: dict | None = None,
    ) -> dict:
        """Forward FEM for all base coils; returns full solution dict.

        Intended for diagnostics, post-processing, and visualisation.  Does
        not compute gradients; use :meth:`objective` for optimisation.

        Logging is controlled by the :attr:`verbose` class attribute.

        Parameters
        ----------
        base_curves_dofs : list[jax.Array] or None
            DOF vectors per base coil.  ``None`` uses initial DOFs from
            ``self.base_curves_jax``.
        base_currents_dofs : jax.Array or None
            Currents per base coil.  ``None`` uses ``self.base_currents_jax``.
        base_support_dofs : dict or None
            Merged support-dofs dict for the whole coil set (as returned by
            :attr:`~coil_fem.simsopt.CoilSupport.support_dofs`).  ``None``
            switches off the beam-attachment weights, leaving only the
            grounded-clamp weights.

        Returns
        -------
        dict with keys:

        * ``'solutions'``     -- list of raw ``ad_wrapper`` outputs, one per base
          coil.  Each element is a ``list[jnp.ndarray]`` in JAX-FEM's multi-physics
          convention; ``solutions[i][0]`` has shape ``(n_nodes, 3)``.
        * ``'displacements'`` -- list of displacement arrays, one per base coil,
          shape ``(n_nodes, 3)``.
        * ``'von_mises'``     -- list of ``(n_cells, n_quads)`` von Mises arrays.
        * ``'mesh_points'``   -- list of updated ``(n_nodes, 3)`` node arrays.
        * ``'support_k'``     -- list of ``(n_surface_quads,)`` Winkler stiffness
          arrays [N/m³] per coil (one entry per surface quadrature point).
        * ``'f_vol'``         -- list of ``(n_cells, n_quads, 3)`` body force
          density arrays [N/m^3] per coil.
        * ``'B_self'``        -- list of ``(n_cells, n_quads, 3)`` self-field
          arrays [T] per coil.
        * ``'B_ext'``         -- list of ``(n_cells, n_quads, 3)`` mutual field
          arrays [T] per coil.
        * ``'u_s'``           -- support DOF vector, shape ``(n_support_dofs,)``,
          or ``None`` for an uncoupled :class:`~coil_fem.coupling.Support`.
          For :class:`~coil_fem.coupling.SupportBeams`, evaluate
          ``self.support.beam_displacement(geom, result['u_s'], xi)`` for the
          closed-form displacement along each beam.
        * ``'support_continuum'`` -- list of dicts, one per
          :attr:`~coil_fem.coupling.Support.continuum_members` entry (empty
          when the support has none).  Each dict has keys ``'name'``,
          ``'sol_list'``, ``'von_mises'``, and ``'mesh_points'``.
        """
        n_base = len(self.base_curves_jax)
        if base_curves_dofs is None:
            base_curves_dofs = [c.dofs for c in self.base_curves_jax]
        if base_currents_dofs is None:
            base_currents_dofs = self.base_currents_jax

        all_gammas, all_gammadashs, all_currents = self._expand_geometry(
            base_curves_dofs, base_currents_dofs
        )

        solved = self._solve_all(
            base_curves_dofs, all_gammas, all_gammadashs, all_currents,
            base_support_dofs,
        )

        # B_self / B_ext come from the same _body_force_at_quads calls already
        # made inside _solve_all; no second Biot-Savart pass needed here.
        vm_list = [
            self.pipelines[i].problem.von_mises_stress(solved['sol_list_by_coil'][i])
            for i in range(n_base)
        ]

        support_continuum = []
        u_s = solved['u_s']
        if u_s is not None and base_support_dofs is not None:
            for member in self.support.continuum_members:
                sol_m = member.solution(u_s, base_support_dofs)
                pts_m = member.mesh_points(base_support_dofs)
                support_continuum.append({
                    'name': member.name,
                    'sol_list': sol_m,
                    'von_mises': member.pipeline.problem.von_mises_stress(sol_m),
                    'mesh_points': pts_m,
                })

        sol_list = solved['sol_list_by_coil']
        return {
            'solutions':       sol_list,                     # list[list[array(n_nodes, 3)]]
            'displacements':   [sol[0] for sol in sol_list], # list[array(n_nodes, 3)]
            'von_mises':       vm_list,
            'mesh_points':     solved['pts_by_coil'],
            'support_k':       solved['stiffness_by_coil'],
            'f_vol':           solved['bf_by_coil'],         # list of (n_cells, n_quads, 3) [N/m^3]
            'B_self':          solved['B_self_by_coil'],     # list of (n_cells, n_quads, 3) [T]
            'B_ext':           solved['B_ext_by_coil'],      # list of (n_cells, n_quads, 3) [T]
            'u_s':             solved['u_s'],                # (n_support_dofs,) or None
            'support_continuum': support_continuum,
        }

    def compute_strain_tensors(
        self,
        base_curves_dofs: list[jax.Array] | None = None,
        base_currents_dofs: jax.Array | None = None,
        base_support_dofs: dict | None = None,
    ) -> dict:
        """Total and thermal strain tensors per base coil.

        Runs the forward FEM (via :meth:`run`) and post-processes the
        displacement field into per-quadrature-point strain tensors.  Uses the
        small-strain additive split ``ε = ε_elastic + ε_th``: the total strain
        ``ε = ½(∇u + ∇uᵀ)`` is purely geometric, while the thermal eigenstrain
        is ``ε_th = −itc · I`` per material.  The stress-producing elastic
        strain is ``eps_total - eps_thermal`` (broadcasts automatically).

        Intended for diagnostics and post-processing; no gradients are
        computed.

        Parameters
        ----------
        base_curves_dofs : list[jax.Array] or None
            DOF vectors per base coil.  ``None`` uses initial DOFs from
            ``self.base_curves_jax``.
        base_currents_dofs : jax.Array or None
            Currents per base coil.  ``None`` uses ``self.base_currents_jax``.
        base_support_dofs : dict or None
            Per-coil support parameters for the support functions.
            ``None`` passes ``dofs=None`` to each coil.

        Returns
        -------
        dict with keys:

        * ``'eps_total'``   -- list of ``(n_cells, n_quads, 3, 3)`` total-strain
          arrays, one per base coil.
        * ``'eps_thermal'`` -- list of thermal-eigenstrain arrays, one per base
          coil: ``(n_cells, n_quads, 3, 3)`` when any material has ``'itc'``,
          otherwise a ``(3, 3)`` zero tensor.
        """
        result = self.run(
            base_curves_dofs=base_curves_dofs,
            base_currents_dofs=base_currents_dofs,
            base_support_dofs=base_support_dofs,
        )

        eps_total_list, eps_thermal_list = [], []
        for i in range(len(self.base_curves_jax)):
            prob = self.pipelines[i].problem
            # Recompute shape_grads from the returned geometry rather than
            # relying on the mutated prob.shape_grads state.
            sg, _, _, _ = recompute_fe_geometry(
                result['mesh_points'][i],
                prob._cells_jnp, prob._sg_ref, prob._sv, prob._qw,
            )
            eps_total, eps_thermal = prob.strain_tensors(
                result['solutions'][i], shape_grads=sg
            )
            eps_total_list.append(eps_total)
            eps_thermal_list.append(eps_thermal)

        return {
            'eps_total':   eps_total_list,    # list of (n_cells, n_quads, 3, 3)
            'eps_thermal': eps_thermal_list,  # list of (n_cells, n_quads, 3, 3) or (3, 3)
        }

    def objective(
        self,
        base_curves_dofs: list[jax.Array],
        base_currents_dofs: jax.Array,
        base_support_dofs: dict | None = None,
        *,
        metrics: tuple[str, ...] = ('max_von_mises',),
    ) -> dict[str, jax.Array]:
        """Per-metric structural objectives, differentiable via ``jax.grad``.

        All requested metrics for a coil are accumulated inside a single
        traced expression, so ``jax.grad(self.objective)`` triggers exactly
        **one** adjoint FEM solve per base coil regardless of metric count.

        Gradients flow through all three positional arguments:

        * ``base_curves_dofs``  → coil shape via mesh geometry + Lorentz force
        * ``base_currents_dofs`` → Lorentz force
        * ``base_support_dofs`` → Winkler BC weights

        Parameters
        ----------
        base_curves_dofs : list[jax.Array]
            DOF vectors, length ``n_base``.
        base_currents_dofs : jax.Array, shape ``(n_base,)``
            Coil currents [A].
        base_support_dofs : dict or None
            Merged support-dofs dict for the whole coil set (as returned by
            :attr:`~coil_fem.simsopt.CoilSupport.support_dofs`).  ``None``
            switches off the beam-attachment weights, leaving only the
            grounded-clamp weights.
        metrics : tuple[str, ...]
            Metric names (static).  Available: ``'max_von_mises'``,
            ``'max_von_mises_lse'``, ``'sq_max_von_mises_lse'``,
            ``'mean_von_mises'``,
            ``'l2_von_mises'``, ``'strain_energy'``.

        Returns
        -------
        dict[str, jax.Array]
            ``{metric_name: scalar}`` reduced over all base coils.

        Examples
        --------
        Scalar objective for L-BFGS-B::

            def J(dofs, currents, support_dofs):
                objs = fem.objective(dofs, currents, support_dofs,
                                     metrics=('max_von_mises_lse',))
                return objs['max_von_mises_lse']

            grad_J = jax.grad(J, argnums=(0, 1, 2))
        """
        n_base = len(self.base_curves_jax)

        # ============================================================================
        # Argument validation
        # ============================================================================
        if not isinstance(base_curves_dofs, (list, tuple)):
            raise TypeError(
                "base_curves_dofs must be a list of jax.Array, "
                f"got {type(base_curves_dofs)}."
            )
        if len(base_curves_dofs) != n_base:
            raise ValueError(
                f"len(base_curves_dofs) = {len(base_curves_dofs)} != "
                f"n_base = {n_base}."
            )
        base_currents_dofs = jnp.asarray(base_currents_dofs)
        if base_currents_dofs.shape != (n_base,):
            raise ValueError(
                f"base_currents_dofs.shape = {base_currents_dofs.shape}, "
                f"expected ({n_base},)."
            )

        metric_fns = [_build_metric_fn(m) for m in metrics]

        # ============================================================================
        # Symmetry expansion (shared across all coils)
        # ============================================================================
        all_gammas, all_gammadashs, all_currents = self._expand_geometry(
            base_curves_dofs, base_currents_dofs
        )

        # ============================================================================
        # Solve all coils (coupled or uncoupled)
        # ============================================================================
        solved = self._solve_all(
            base_curves_dofs, all_gammas, all_gammadashs, all_currents,
            base_support_dofs,
        )

        # ============================================================================
        # Per-coil metric accumulation
        # ============================================================================
        # Max-type metrics reduce across coils with ``max`` (worst-coil peak);
        # all other metrics accumulate with ``sum``.
        totals = {
            m: (jnp.full((), -jnp.inf) if m in _METRIC_REGISTRY_MAX
                else jnp.zeros(()))
            for m in metrics
        }
        for i in range(n_base):
            pts_i  = solved['pts_by_coil'][i]
            sol    = solved['sol_list_by_coil'][i]
            prob_i = self.pipelines[i].problem

            # Use the FE geometry pre-computed in _solve_all instead of
            # recomputing from pts_i.  This is correct because pts_i in the
            # metrics loop is the same array that was passed to
            # _jit_fe_geom_fns[i] inside _solve_all; the cached (sg, JxW) are
            # therefore consistent with sol.  Avoids a third
            # recompute_fe_geometry call per coil per objective evaluation.
            sg_ext  = solved['sg_by_coil'][i]
            jxw_ext = solved['jxw_by_coil_fe'][i]

            for m, fn in zip(metrics, metric_fns):
                val_i = fn(
                    prob_i, sol, prob_i.lam_q, prob_i.mu_q,
                    shape_grads=sg_ext, JxW=jxw_ext,
                )
                if m in _METRIC_REGISTRY_MAX:
                    totals[m] = jnp.maximum(totals[m], val_i)
                else:
                    totals[m] = totals[m] + val_i

        # ============================================================================
        # Support continuum members (e.g. CSR ring)
        # ============================================================================
        u_s = solved['u_s']
        if u_s is not None and base_support_dofs is not None:
            sdofs = base_support_dofs
            for member in self.support.continuum_members:
                pts_m = member.mesh_points(sdofs)
                prob_m = member.pipeline.problem
                sg_m, jxw_m, _, _ = recompute_fe_geometry(
                    pts_m, prob_m._cells_jnp, prob_m._sg_ref,
                    prob_m._sv, prob_m._qw,
                )
                sol_m = member.solution(u_s, sdofs)
                for m, fn in zip(metrics, metric_fns):
                    val_m = fn(
                        prob_m, sol_m, member.pipeline.lam, member.pipeline.mu,
                        shape_grads=sg_m, JxW=jxw_m,
                    )
                    if m in _METRIC_REGISTRY_MAX:
                        totals[m] = jnp.maximum(totals[m], val_m)
                    else:
                        totals[m] = totals[m] + member.sym_weight * val_m

        return totals

    # ============================================================================
    # Winkler weight helper (called from run, objective, and visualisation)
    # ============================================================================

    def _support_weights(
        self,
        coil_idx: int,
        pts_i: jax.Array,
        curves_jax: list,
        support_dofs: dict | None,
        *,
        geom: dict | None = None,
        at: str = 'quads',
    ) -> tuple[jax.Array, jax.Array]:
        """Grounded-clamp and beam-attachment weights for coil ``coil_idx``.

        Parameters
        ----------
        coil_idx : int
            Base-coil index.
        pts_i : (n_nodes, 3) traced
        curves_jax : list[CurveXYZFourierJAX]
            Differentiable centreline curves for **all** base coils.
        support_dofs : dict or None
            Full merged support-dofs dict for the coil set.  Passed directly to
            :meth:`~coil_fem.coupling.Support.compute_weights`.
        geom : dict or None
            Pre-computed beam geometry from
            :meth:`~coil_fem.coupling.Support.beam_geometry`.
        at : ``'quads'`` or ``'nodes'``
            Point set at which to evaluate the weight function.  ``'quads'``
            (default) returns ``(n_surface_quads,)`` arrays for the solve;
            ``'nodes'`` returns ``(n_surface_nodes,)`` arrays for visualisation.

        Returns
        -------
        w_g, w_a : jax.Array
            Grounded-clamp and beam-attachment weight fields.
        """
        pipeline = self.pipelines[coil_idx]
        if at == 'nodes':
            surf_pts = pts_i[pipeline.surface_node_indices]
        else:
            surf_pts = pipeline.surface_quad_points(pts_i)
        kw = {'geom': geom} if geom is not None else {}
        return self.support.compute_weights(
            coil_idx, surf_pts, curves_jax, support_dofs, **kw
        )

    # ============================================================================
    # Properties
    # ============================================================================

    @functools.cached_property
    def meshes(self) -> list[FramedCurveMesh]:
        """Per-coil mesh objects (one per base coil), i.e. ``pipeline.mesh``."""
        return [p.mesh for p in self.pipelines]

    @property
    def n_nodes(self) -> list[int]:
        """Node counts per base coil."""
        return [m.points.shape[0] for m in self.meshes]

    @property
    def n_cells(self) -> list[int]:
        """Cell counts per base coil."""
        return [m.cells.shape[0] for m in self.meshes]
        
    # ============================================================================
    # Visualisation
    # ============================================================================

    def plot_support(
        self,
        *,
        base_curves_dofs: list[jax.Array] | None = None,
        base_support_dofs: dict | None = None,
        ax=None,
        s: float = 0.1,
        cmap: str = "viridis",
        color="C0",
        simple_mode: bool = False,
        beam_color="k",
        beam_lw: float = 1.5,
        **kwargs,
    ):
        """Scatter-plot the mesh nodes of every base coil coloured by Winkler weight.

        For :class:`~coil_fem.coupling.SupportBeams`, also draws beam segments
        as line collections when ``base_support_dofs`` is provided.

        Parameters
        ----------
        base_curves_dofs : list[jax.Array] or None
            DOF vectors used to evaluate current surface positions.  ``None``
            uses the initial DOFs from ``self.base_curves_jax``.
        base_support_dofs : dict or None
            Merged support-dofs dict for the whole coil set.  ``None``
            (default) switches off the beam-attachment weights, leaving only
            the grounded-clamp weights.
        ax : mpl_toolkits.mplot3d.axes3d.Axes3D or None
            Existing 3-D axes to draw on.  ``None`` (default) creates a new
            figure and 3-D axes.
        s : float
            Marker size for the scatter (default ``0.1``).
        cmap : str
            Matplotlib colormap name for the support weights (default
            ``"viridis"``).  Ignored when ``simple_mode`` is ``True``.
        color : color-like
            Single marker colour used only when ``simple_mode`` is ``True``
            (default ``"C0"``).
        simple_mode : bool
            When ``True``, disable the colormap and colorbar: every point is
            drawn in a single ``color`` and the support weight (guaranteed in
            ``[0, 1]``) is used as each point's **alpha**, so fully supported
            nodes are opaque and free nodes are invisible.
        beam_color : color-like
            Colour of the beam line segments (default ``"k"``).  Ignored when
            the support has no beams.
        beam_lw : float
            Line width of the beam segments (default ``1.5``).
        **kwargs
            Extra keyword arguments forwarded to :meth:`ax.scatter`
            (e.g. ``marker``, ``facecolors``, ``edgecolors``).

        Returns
        -------
        ax : mpl_toolkits.mplot3d.axes3d.Axes3D
            The 3-D axes used for the plot.  The parent figure is available as
            ``ax.get_figure()``.
        """
        import matplotlib.pyplot as plt
        from matplotlib.colors import to_rgb

        if base_curves_dofs is None:
            base_curves_dofs = [c.dofs for c in self.base_curves_jax]

        curves_jax = self.curves_from_dofs(base_curves_dofs)

        if ax is None:
            _, ax = plt.subplots(subplot_kw={"projection": "3d"})
        fig = ax.get_figure()

        sc = None
        for i, coil_mesh in enumerate(self.meshes):
            pts_i   = coil_mesh.mesh_points_from_dofs(base_curves_dofs[i])
            pts_np  = onp.asarray(pts_i, dtype=onp.float64)
            n_nodes = pts_np.shape[0]

            surf_idx = onp.asarray(
                self.pipelines[i].surface_node_indices, dtype=onp.int32
            )
            w_g, w_a = self._support_weights(
                i, pts_i, curves_jax, base_support_dofs, at='nodes',
            )
            weight_full = onp.zeros(n_nodes, dtype=onp.float64)
            weight_full[surf_idx] = onp.asarray(w_g + w_a, dtype=onp.float64)

            if simple_mode:
                rgba = onp.empty((n_nodes, 4), dtype=onp.float64)
                rgba[:, :3] = to_rgb(color)
                rgba[:, 3] = onp.clip(weight_full, 0.0, 1.0)
                scatter_kw = dict(kwargs)
                if str(scatter_kw.get("facecolors")) == "none":
                    scatter_kw.setdefault("edgecolors", rgba)
                else:
                    scatter_kw.setdefault("facecolors", rgba)
                ax.scatter(
                    pts_np[:, 0], pts_np[:, 1], pts_np[:, 2],
                    s=s, **scatter_kw,
                )
            else:
                sc = ax.scatter(
                    pts_np[:, 0], pts_np[:, 1], pts_np[:, 2],
                    s=s, c=weight_full, cmap=cmap, vmin=0.0, vmax=1.0,
                    **kwargs,
                )

        if sc is not None and not simple_mode:
            fig.colorbar(sc, ax=ax, label="support weight")
        ax.set_xlabel("x [m]")
        ax.set_ylabel("y [m]")
        ax.set_zlabel("z [m]")

        if base_support_dofs is not None and hasattr(self.support, 'beam_segments'):
            from mpl_toolkits.mplot3d.art3d import Line3DCollection
            segs = self.support.beam_segments(curves_jax, base_support_dofs)  # (N, 2, 3)
            ax.add_collection3d(
                Line3DCollection(segs, colors=beam_color, linewidths=beam_lw)
            )

        return ax

    def plot(
        self,
        *,
        base_curves_dofs: list[jax.Array] | None = None,
        base_currents_dofs: jax.Array | None = None,
        base_support_dofs: dict | None = None,
        ax=None,
        cmap: str = "viridis",
        axis_equal: bool = True,
    ):
        """Plot exterior tet faces coloured by quad-averaged von Mises stress.

        Renders the exterior faces of every tetrahedron as coloured
        triangles whose colour is the owning cell's quad-averaged von Mises
        stress (in Pa). 

        Only ``TET4`` / ``TET10`` meshes are supported, since the surface
        rendering relies on triangular element faces.

        Parameters
        ----------
        base_curves_dofs : list[jax.Array] or None
            DOF vectors per base coil.  ``None`` uses initial DOFs from
            ``self.base_curves_jax``.
        base_currents_dofs : jax.Array or None
            Currents per base coil.  ``None`` uses ``self.base_currents_jax``.
        base_support_dofs : dict or None
            Per-coil support parameters for the support functions.
        ax : mpl_toolkits.mplot3d.axes3d.Axes3D or None
            Existing 3-D axes to draw on.  ``None`` (default) creates a new
            figure and 3-D axes.
        cmap : str
            Matplotlib colormap name for the von Mises surface (default
            ``"viridis"``).
        axis_equal : bool
            If ``True`` (default) scale the three axes equally via
            :func:`simsopt.geo.plotting.fix_matplotlib_3d`.

        Returns
        -------
        ax : mpl_toolkits.mplot3d.axes3d.Axes3D
            The 3-D axes used for the plot.  The parent figure is available as
            ``ax.get_figure()``.
        """
        import matplotlib.pyplot as plt
        from matplotlib.colors import Normalize
        from matplotlib.cm import ScalarMappable
        from mpl_toolkits.mplot3d.art3d import Poly3DCollection

        # ============================================================================
        # Mesh-type check: surface rendering needs triangular tet faces
        # ============================================================================
        for m in self.meshes:
            if m.ele_type not in ("TET4", "TET10"):
                raise NotImplementedError(
                    "CoilFEM.plot only supports TET4/TET10 meshes; "
                    f"found ele_type={m.ele_type!r}."
                )

        if ax is None:
            _, ax = plt.subplots(subplot_kw={"projection": "3d"})
        fig = ax.get_figure()

        # ============================================================================
        # Forward FEM for von Mises + node geometry
        # ============================================================================
        result = self.run(
            base_curves_dofs=base_curves_dofs,
            base_currents_dofs=base_currents_dofs,
            base_support_dofs=base_support_dofs,
        )

        # Local tetrahedron faces (corner nodes only; TET10-safe).
        tet_faces = onp.array(
            [[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]], dtype=onp.int64
        )

        coil_tris: list = []
        coil_vals: list = []
        for i, mesh in enumerate(self.meshes):
            pts_np = onp.asarray(result["mesh_points"][i], dtype=onp.float64)
            vm_cell = onp.asarray(
                jnp.mean(result["von_mises"][i], axis=-1), dtype=onp.float64
            )  # (n_cells,) [Pa]

            corners = onp.asarray(mesh.cells, dtype=onp.int64)[:, :4]  # (n_cells, 4)
            n_cells = corners.shape[0]

            faces = corners[:, tet_faces].reshape(-1, 3)              # (n_cells*4, 3)
            owner = onp.repeat(onp.arange(n_cells), tet_faces.shape[0])

            # Boundary faces appear in exactly one tet (unique sorted key).
            keys = onp.sort(faces, axis=1)
            _, inv, counts = onp.unique(
                keys, axis=0, return_inverse=True, return_counts=True
            )
            inv = onp.asarray(inv).ravel()  # numpy 2.0 may return (n, 1)
            boundary = counts[inv] == 1

            bfaces = faces[boundary]           # (n_bf, 3) node indices
            bowner = owner[boundary]           # (n_bf,)
            coil_tris.append(pts_np[bfaces])   # (n_bf, 3, 3)
            coil_vals.append(vm_cell[bowner])  # (n_bf,)

        all_vals = onp.concatenate(coil_vals) if coil_vals else onp.zeros(1)
        norm = Normalize(vmin=float(all_vals.min()), vmax=float(all_vals.max()))
        colormap = plt.get_cmap(cmap)

        for tris, vals in zip(coil_tris, coil_vals):
            coll = Poly3DCollection(tris)
            coll.set_facecolor(colormap(norm(vals)))
            coll.set_edgecolor("none")
            ax.add_collection3d(coll)

        sm = ScalarMappable(norm=norm, cmap=colormap)
        sm.set_array([])
        fig.colorbar(sm, ax=ax, label="von Mises [Pa]")

        if axis_equal:
            try:
                from simsopt.geo.plotting import fix_matplotlib_3d
                fix_matplotlib_3d(ax)
            except ImportError:  # pragma: no cover
                pass

        return ax

    def to_vtu(
        self,
        out_dir: str = ".",
        *,
        run: bool = True,
        prefix: str = "",
        base_curves_dofs: list[jax.Array] | None = None,
        base_currents_dofs: jax.Array | None = None,
        base_support_dofs: dict | None = None,
        n_sub: int = 20,
        phi_range: tuple[float, float] | None = None,
    ) -> list[str]:
        """Export the coil meshes (and support / beams) as VTU files.

        All base coils are written into a single
        ``{out_dir}/{prefix}coils.vtu`` as one unstructured mesh, with an
        ``owner_coil`` int cell field giving the base-coil index of every cell
        (no ``owner_sym`` — only one field period / half-period is exported).
        When ``run`` is ``True`` a forward FEM solve is performed and the
        deformed-state fields are included; when ``run`` is ``False`` only the
        geometry and Winkler-support weights are written (no solve).

        Files written:

        * ``{out_dir}/{prefix}coils.vtu`` — merged conductor mesh.
          ``phi_range`` truncates this file only; beam and support files
          are written in full.

          - point fields ``w_clamp``, ``w_attach``, ``k_clamp_Npm3``,
            ``k_attach_Npm3`` — grounded-clamp / beam-attachment weights and
            stiffnesses [N/m³] (always).
          - cell field ``owner_coil`` — base-coil index per cell (always).
          - cell field ``material_id`` — material index per cell (always).
          - point field ``displacement_m`` — nodal displacement
            ``(n_nodes, 3)`` [m] (``run`` only).
          - cell field ``von_mises_MPa`` — quad-averaged von Mises stress
            ``(n_cells,)`` [MPa] (``run`` only).
          - cell field ``f_vol_Npm3`` — quad-averaged volumetric body-force
            ``(n_cells, 3)`` [N/m³] (``run`` only).
          - cell fields ``B_self_T`` / ``B_ext_T`` — quad-averaged self /
            external field ``(n_cells, 3)`` [T] (``run`` only).

        * ``{out_dir}/{prefix}beams.vtu`` — beam free-span polyline, written
          only when ``base_support_dofs`` is given and the support has beams.
          With ``run`` each beam is subdivided into ``n_sub`` segments carrying
          the closed-form ``displacement_m``; without ``run`` a single straight
          segment per beam on ``[ξ_start, ξ_end]`` is written.  Cell fields
          ``beam_type`` (CC=0, CF=1, CR=2), ``coil_index``, ``beam_length``.

        * ``{out_dir}/{prefix}{name}.vtu`` — one file per
          :attr:`~coil_fem.coupling.Support.continuum_members` entry, with the
          support weights (and ``displacement_m`` / ``von_mises_MPa`` when
          ``run``).

        Parameters
        ----------
        out_dir : str
            Output directory.  Created if it does not exist.
        run : bool
            When ``True`` (default) run the forward FEM solve and include the
            deformed-state fields; when ``False`` export geometry and support
            weights only.
        prefix : str
            File-name prefix (default ``""``).
        base_curves_dofs : list[jax.Array] or None
            DOF vectors per base coil.  ``None`` uses initial DOFs from
            ``self.base_curves_jax``.
        base_currents_dofs : jax.Array or None
            Currents per base coil.  ``None`` uses ``self.base_currents_jax``.
            Only used when ``run`` is ``True``.
        base_support_dofs : dict or None
            Per-coil support parameters for the support functions.
        n_sub : int
            Number of sub-segments per beam in ``{prefix}beams.vtu`` when
            ``run`` (default 20).  Ignored when the support has no beam network.
        phi_range : tuple[float, float] or None
            ``(lo, hi)`` with ``0 <= lo < hi <= 1``.  ``coils.vtu`` then
            contains only cells whose phi-slice centre
            ``(phi_cell_idx + 0.5) / n_phi`` lies in ``[lo, hi]``; unused
            nodes are dropped.  ``None`` (default) writes every cell.

        Returns
        -------
        list[str]
            Paths of all files written, in order.

        Raises
        ------
        ValueError
            ``phi_range`` is outside ``0 <= lo < hi <= 1``, or it selects
            no cells.
        """
        if phi_range is not None:
            lo, hi = float(phi_range[0]), float(phi_range[1])
            if not (0.0 <= lo < hi <= 1.0):
                raise ValueError(
                    "phi_range must satisfy "
                    f"0 <= phi_range[0] < phi_range[1] <= 1, got {phi_range}."
                )
            phi_range = (lo, hi)

        if base_curves_dofs is None:
            base_curves_dofs = [c.dofs for c in self.base_curves_jax]

        curves_jax = self.curves_from_dofs(base_curves_dofs)
        k_clamp = float(self.support.k_clamp)
        k_attach = float(self.support.k_attachment)

        result = None
        if run:
            result = self.run(
                base_curves_dofs=base_curves_dofs,
                base_currents_dofs=base_currents_dofs,
                base_support_dofs=base_support_dofs,
            )

        os.makedirs(out_dir, exist_ok=True)
        written: list[str] = []

        # Merged conductor mesh: accumulate every base coil into one file.
        all_points: list = []
        all_conn: list = []
        owner_coil: list = []
        pt_accum: dict[str, list] = {
            "displacement_m": [], "w_clamp": [], "w_attach": [],
            "k_clamp_Npm3": [], "k_attach_Npm3": [],
        }
        cell_accum: dict[str, list] = {
            "von_mises_MPa": [], "f_vol_Npm3": [], "B_self_T": [], "B_ext_T": [],
            "material_id": [],
        }
        node_offset = 0
        n_kept = 0
        cell_type = self.meshes[0].meshio_cell_type

        for i, coil_mesh in enumerate(self.meshes):
            if coil_mesh.meshio_cell_type != cell_type:
                raise ValueError(
                    "to_vtu: all coils must share one meshio cell type; coil "
                    f"{i} is {coil_mesh.meshio_cell_type!r}, expected "
                    f"{cell_type!r}"
                )

            cells_i = onp.asarray(coil_mesh.cells, dtype=onp.int32)
            keep = onp.ones(cells_i.shape[0], dtype=bool)
            if phi_range is not None:
                phi_c = (onp.asarray(coil_mesh.phi_cell_idx) + 0.5) / coil_mesh.n_phi
                keep = (phi_c >= phi_range[0]) & (phi_c <= phi_range[1])
            if not onp.any(keep):
                continue

            if run:
                pts_np = onp.asarray(result['mesh_points'][i], dtype=onp.float64)
            else:
                pts_np = onp.asarray(
                    coil_mesh.mesh_points_from_dofs(base_curves_dofs[i]),
                    dtype=onp.float64,
                )
            n_nodes = pts_np.shape[0]

            # Point fields: Winkler support weights (always written).
            # Computed on the full mesh, then restricted to the kept nodes.
            pts_i = jnp.asarray(pts_np)
            surf_idx = onp.asarray(
                self.pipelines[i].surface_node_indices, dtype=onp.int32
            )
            w_g, w_a = self._support_weights(
                i, pts_i, curves_jax, base_support_dofs, at='nodes',
            )
            w_g_full = onp.zeros(n_nodes, dtype=onp.float64)
            w_a_full = onp.zeros(n_nodes, dtype=onp.float64)
            w_g_full[surf_idx] = onp.asarray(w_g, dtype=onp.float64)
            w_a_full[surf_idx] = onp.asarray(w_a, dtype=onp.float64)

            used, conn = onp.unique(cells_i[keep], return_inverse=True)
            conn = conn.reshape(-1, cells_i.shape[1]).astype(onp.int32) + node_offset
            pt_accum["w_clamp"].append(w_g_full[used])
            pt_accum["w_attach"].append(w_a_full[used])
            pt_accum["k_clamp_Npm3"].append(w_g_full[used] * k_clamp)
            pt_accum["k_attach_Npm3"].append(w_a_full[used] * k_attach)

            # Deformed-state fields (forward solve only).
            if run:
                pt_accum["displacement_m"].append(onp.asarray(
                    result['displacements'][i], dtype=onp.float64,
                )[used])
                cell_accum["von_mises_MPa"].append(onp.asarray(
                    jnp.mean(result['von_mises'][i], axis=-1) / 1e6,
                    dtype=onp.float64,
                )[keep])
                cell_accum["f_vol_Npm3"].append(onp.asarray(
                    jnp.mean(result['f_vol'][i], axis=1), dtype=onp.float64,
                )[keep])
                cell_accum["B_self_T"].append(onp.asarray(
                    jnp.mean(result['B_self'][i], axis=1), dtype=onp.float64,
                )[keep])
                cell_accum["B_ext_T"].append(onp.asarray(
                    jnp.mean(result['B_ext'][i], axis=1), dtype=onp.float64,
                )[keep])

            all_points.append(pts_np[used])
            all_conn.append(conn)
            owner_coil.append(onp.full(int(keep.sum()), i, dtype=onp.int32))
            cell_accum["material_id"].append(onp.asarray(coil_mesh.material_id)[keep])
            node_offset += used.shape[0]
            n_kept += int(keep.sum())

        if n_kept == 0:
            raise ValueError(f"to_vtu: phi_range={phi_range} selects no cells.")

        point_data = {k: onp.concatenate(v) for k, v in pt_accum.items() if v}
        cell_data = {k: [onp.concatenate(v)] for k, v in cell_accum.items() if v}
        cell_data["owner_coil"] = [onp.concatenate(owner_coil)]

        coils_path = os.path.join(out_dir, f"{prefix}coils.vtu")
        meshio.Mesh(
            points=onp.vstack(all_points),
            cells=[(cell_type, onp.vstack(all_conn))],
            point_data=point_data,
            cell_data=cell_data,
        ).write(coils_path)
        written.append(coils_path)

        # Beam free-span mesh (SupportBeams only). The no-solve case is just
        # the solved case with one segment per beam and no displacement.
        if (base_support_dofs is not None
                and hasattr(self.support, 'n_beams_total')
                and self.support.n_beams_total > 0):
            solved = run and result['u_s'] is not None
            n_seg = n_sub if solved else 1
            geom = self.support.beam_geometry(curves_jax, base_support_dofs)
            x_s = onp.asarray(geom['x_start'], dtype=onp.float64)
            x_e = onp.asarray(geom['x_end'], dtype=onp.float64)

            t = jnp.linspace(0.0, 1.0, n_seg + 1)
            xi = geom['xi_start'][:, None] + t[None, :] * (
                geom['xi_end'] - geom['xi_start']
            )[:, None]
            xi_np = onp.asarray(xi, dtype=onp.float64)
            pts = x_s[:, None, :] + xi_np[..., None] * (x_e - x_s)[:, None, :]
            n_beams, n_pts_per_beam, _ = pts.shape

            base_idx = (onp.arange(n_beams) * n_pts_per_beam)[:, None]
            local = onp.arange(n_seg)[None, :]
            conn = onp.stack([base_idx + local, base_idx + local + 1], axis=-1)
            conn = conn.reshape(-1, 2).astype(onp.int32)

            point_data = {}
            if solved:
                point_data["displacement_m"] = onp.asarray(
                    self.support.beam_displacement(geom, result['u_s'], xi),
                    dtype=onp.float64,
                ).reshape(-1, 3)

            coil_idx_arr, beam_type = self.support.beam_labels()
            L_eff = onp.asarray(geom['L_eff'], dtype=onp.float64)
            beam_path = os.path.join(out_dir, f"{prefix}beams.vtu")
            meshio.Mesh(
                points=pts.reshape(-1, 3),
                cells=[("line", conn)],
                point_data=point_data,
                cell_data={
                    "beam_type":   [onp.repeat(beam_type, n_seg)],
                    "coil_index":  [onp.repeat(coil_idx_arr, n_seg)],
                    "beam_length": [onp.repeat(L_eff, n_seg)],
                },
            ).write(beam_path)
            written.append(beam_path)

        # Support continuum members (e.g. CSR ring).
        if base_support_dofs is not None and not (run and result['u_s'] is None):
            u_s = result['u_s'] if run else None
            for member in self.support.continuum_members:
                mesh = member.pipeline.mesh
                pts_np = onp.asarray(
                    member.mesh_points(base_support_dofs), dtype=onp.float64,
                )
                if run:
                    sol_m = member.solution(u_s, base_support_dofs)
                    pt_data = {
                        "displacement_m": onp.asarray(sol_m[0], dtype=onp.float64),
                        **member.vtu_point_data(
                            curves_jax, base_support_dofs, u_s,
                        ),
                    }
                    cell_data_m = {"von_mises_MPa": [onp.asarray(
                        jnp.mean(
                            member.pipeline.problem.von_mises_stress(sol_m),
                            axis=-1,
                        ) / 1e6,
                        dtype=onp.float64,
                    )]}
                else:
                    pt_data = member.vtu_point_data(
                        curves_jax, base_support_dofs, None,
                    )
                    cell_data_m = {}
                member_path = os.path.join(out_dir, f"{prefix}{member.name}.vtu")
                meshio.Mesh(
                    points=pts_np,
                    cells=[(
                        mesh.meshio_cell_type,
                        onp.asarray(mesh.cells, dtype=onp.int32),
                    )],
                    point_data=pt_data,
                    cell_data=cell_data_m,
                ).write(member_path)
                written.append(member_path)

        return written

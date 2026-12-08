# `CoilFEMObjective.dJ()` reference flowchart

A maintainer's map of what happens on one gradient evaluation, which data is
static or traced, what is cached, where the large linear solves are, and which
design decisions must survive future features and optimisations.

Scope: coil-fem only. simsopt `Optimizable` / DOF-tree mechanics are collapsed
into a single host box (`_read_dofs`). Paths are relative to `src/coil_fem/`
unless stated otherwise. Line numbers were checked on branch
`beam-endpoint-fix` (identical to `main` at the time of writing). Commits are
cited by short hash; most commits appear twice in `git log` (mirror pairs), so
either hash of a pair works.

Contents

0. Legend
1. Quantity table
2. Bundle anatomy
3. In-place mutation inventory
4. Initialization order
5. Per-iteration `dJ()` flowchart
6. Large linear solves
7. Solver split points (monolithic / staggered / uncoupled)
8. Chunking and memory
9. Design decisions and invariants (do not break)
10. Back-and-forth timeline
11. Stale documentation warnings

---

## 0. Legend

Markers used in tables and prose:

| Marker | Meaning |
|---|---|
| **[B]** | Bundle: a pytree class, `dict`, `NamedTuple`/tuple, frozen dataclass, or ragged list that packs several pieces of data. Fields are listed in section 2. |
| **[M]** | Mutated in place on an existing object rather than returned. Orange in the charts. Inventory and safety rules in section 3. |
| S / T | Static (numpy, Python scalar, closure constant, `aux_data`, jit `static_argnums`) / Traced (JAX tracer under the outer jit). |

Mermaid conventions (all charts):

- `[[...]]` subroutine box: static or cached data built once.
- `(...)` rounded box: traced per-iteration computation or data.
- `{{...}}` hexagon: bundle **[B]**, labelled with its container type.
- `(((...)))` double circle labelled `LINEAR SOLVE`: a large sparse direct solve.
- Orange box with a dotted `writes` edge: an in-place write **[M]**.
- Subgraph titled `JIT ...`: a `jax.jit` boundary. Subgraphs titled `inner jit ...`
  are nested jits (they inline into the outer XLA program when the outer jit
  exists, and only matter on eager / CPU paths). `custom_vjp` and
  `jax.checkpoint` boundaries are also subgraphs, titled accordingly.

---

## 1. Quantity table

"Per-iter" = recomputed every `dJ()`. "In `_bwd`" = recomputed again inside the
monolithic `custom_vjp` backward (`coupling/drivers.py:504-595`).

### 1a. Traced, per iteration

| Quantity | Shape | Built in | S/T | Per-iter / cached | In `_bwd`? | Kind | Notes |
|---|---|---|---|---|---|---|---|
| `cdofs` | list `n_base` x `(n_dofs_i,)` | `objectives.py:_read_dofs` (232) | T | per-iter | input | **[B]** list | Full curve DOFs (fixed ones too). |
| `idofs` | `(n_base,)` | `_read_dofs` | T | per-iter | input | array | Base currents. |
| `sdofs` | dict | `coil_support.support_dofs` | T | per-iter | input | **[B]** dict (ragged lists) | Sorted classes decode `dphis*` -> `phis*` on the host, outside the trace. |
| `all_gammas`, `all_gammadashs` | `(n_total, n_quad, 3)` | `coil_fem.py:_expand_geometry` (453) | T | per-iter | no | array | Symmetry-expanded filaments for Biot-Savart. |
| `all_currents` | `(n_total,)` | same | T | per-iter | no | array | |
| `curves_jax_list` | list of `CurveXYZFourierJAX` | `curves_from_dofs` (593), called at 660 | T leaves / S aux | per-iter | **yes** (`_make_curves`) | **[B]** pytree | quadpoints and order are static aux. |
| `support_geom` | dict | `support.beam_geometry` (668) | T | per-iter, shared within one trace (see 1c) | **yes, must** | **[B]** dict | Shared by weights + forward assemble. Never reused in `_bwd` (section 9). |
| `pts_i` | `(n_nodes_i, 3)` | `mesh.mesh_points_from_dofs` (682) | T | per-iter | no (residual) | array | Mesh sweep incl. RMF `lax.scan`. |
| `fe_geom_i` = `(sg, jxw, vgj, pqp)` | `sg (n_cells, n_quads, n_npc, 3)`, `jxw (n_cells, n_quads)`, `pqp (n_cells, n_quads, 3)` | `_jit_fe_geom_fns[i]` (685) | T | per-iter, computed once and threaded to body force, `set_params`, metrics | no (passed in) | **[B]** tuple | Dominant dense FEM tensor (TET10 >> TET4). |
| `bf_i`, `B_self_i`, `B_ext_i` | `(n_cells, n_quads, 3)` | `_jit_body_force_fns[i]` (686) | T | per-iter | no | array | Biot-Savart is checkpointed (section 8). |
| `w_g_i`, `w_a_i` | `(n_surface_quads,)` | `_support_weights` -> `support.compute_weights` (691) | T | per-iter | no | array | Grounded-clamp / beam-attachment weights. |
| `k_i` | `(n_surface_quads,)` | `support.stiffness` (695) | T | per-iter | no | array | `k_clamp*w_g + k_attachment*w_a` [N/m^3]. |
| `driver_params` | dict | `_solve_all` (705) | T | per-iter | n/a | **[B]** dict | Hand-off from `CoilFEM` to drivers. |
| per-coil `params` | dict | `drivers.py:_coil_params` (426) | T | per-iter | **yes** | **[B]** dict | Input to `set_params`. |
| surface quad pts, surface `JxW` | `(n_surface_quads, 3)`, `(n_surface_quads,)` | `_surf_quad_pts`, `_surf_jxw` (418-424) | T | per-iter (also computed in `_support_weights`) | **yes** | list of arrays | Minor duplicate work. |
| `V_jax` (K_cc values) | `(nnz_cc_i,)` | `pipeline.assemble_coo` -> `compute_newton_vars` | T | per-iter | no (Jacobian not reassembled; residual only) | array **[M]** | Stored on `problem.V_jax`. |
| `load` (f_c) | `(n_dofs_i,)` | same, `-R(0)` | T | per-iter | no | array | By-product of the same assembly. |
| `V_ss` | `(nnz_ss,)` | `support.support_values` | T | per-iter | **yes** | array | CSR variant also assembles ring stiffness via `_csr_pipeline.assemble_coo` (**[M]**). |
| `V_cs`, `V_sc` | `(nnz_cs,)`, `(nnz_sc,)` | `support.coupling_values` | T | per-iter | **yes** | array | Quad-point weights folded to nodes. |
| `V_merged` | `(nnz_coo,)` | `_assemble_merged_values` (436) | T | per-iter | no (**residual**) | array | Largest custom_vjp residual. |
| `f_merged` | `(n_total_dofs,)` | same | T | per-iter | no | array | Support rows are zero. |
| `csr_values` | `(nnz_csr,)` | `assemble_csr_values` | T | per-iter | **yes** (rebuilt from `V_merged`) | array | Scatter COO -> CSR order. |
| `sol_flat` | `(n_total_dofs,)` | `solver_K` | T | per-iter | no (residual) | array | Forward solution. |
| `u_c_i`, `u_s` | `(n_nodes_i, 3)`, `(n_s,)` | `solve_monolithic` (740-747) | T | per-iter | no | array | Slices of `sol_flat`. |
| `lambda_flat` | `(n_total_dofs,)` | `_bwd` adjoint solve | T | reverse only | - | array | Adjoint variable. |
| `_fwd` residuals | tuple | `_fwd` (500) | T | per-iter | consumed | **[B]** tuple | `(bcd, sdofs, pts, bf, k, fe_geom, sol_flat, geom, V_merged)`. |
| metrics `totals` | dict of scalars | `objective` (1016-1067) | T | per-iter | no | **[B]** dict | Max-type reduced with `max`, others summed. |
| `J` | scalar | `_weighted_J` | T | per-iter | - | scalar | |
| grads | mirrors `(cdofs, idofs, sdofs)` | `value_and_grad` | T -> host | per-iter | - | **[B]** list / array / dict | |

### 1b. Static, built once

Statics depend only on constructor inputs (mesh topology, materials, beam
connectivity, solver choice), never on the DOFs. They are built eagerly in
`__init__`, have no key, are never invalidated, and enter the trace as closure
constants or static jit arguments. Dropping one breaks correctness: it is part
of the problem definition. Dropping a cache (1c) only costs time.

- **Jit capture caveat.** A jit copies in the static values it saw at its
  first trace. Changing a static afterwards is silently ignored by the
  compiled program. This is why `bind_coil_meshes` re-jits `beam_geometry`
  after storing the section metadata (`beam_network.py:705`). Rule: never
  change a static after the first trace without rebuilding the jits that
  close over it.

| Quantity | Built in | Kind | Notes |
|---|---|---|---|
| `MonolithicStatic` | `drivers.py:build_monolithic_static` (209), called from `coil_fem.py:389` | **[B]** frozen dataclass | Offsets, COO patterns, CSR maps, solver handle, `merged_solve`. |
| `merged_solve` | same (477) | `custom_vjp` closure | Closes over pipelines, support, patterns, `surf_interp_by_coil`. |
| `solver_K` (`CuDSSSolver`) | same (379) | **[B]** `eqx.Module` | CSR pattern fields are static; hidden native state (section 3). |
| `problem.I`, `problem.J` | `LinearElasticity3D.custom_init` (346-347) | numpy | Includes appended Winkler face blocks (**[M]** at init). |
| `_cells_jnp`, `_sg_ref`, `_sv`, `_qw`, face refs | `custom_init` (264-353) | device constants | Closed over by `_jit_fe_geom_fns`. |
| `lam_q`, `mu_q`, `rho_q`, `eps_th_q`, `current_weight_q` | `custom_init` (363-368) | device constants | Per-quad material fields. |
| `_sel_face_sv`, `_surf_face_to_surf_node`, `_surf_unique_global_nodes` | `custom_init` (447-449) | device constants | Quad -> node folding for K_cs/K_sc. |
| `phi_quad`, `uv_quad` | `mesh.attach_ref_coords(problem)` (`pipelines.py:61`) | numpy | Used by body force (static per-cell curve parameter). |
| `_support_I`, `_support_J`, `_tfm_Q`, `_cc_groups`, beam counts | `SupportBeams.__init__` | numpy / tuples | Static beam topology. |
| CSR ring: `_csr_I/J/W`, seam reduction, `_csr_endcap_mask` | `SupportBeamsCSR.__init__` (131-132) | numpy | Ring mesh + pipeline built in the support. |
| `_coil_pipelines` | `bind_coil_meshes(self.pipelines)` (`coil_fem.py:386`) | tuple of pipelines | Coil surface for the attachment-centroid stations and `L_eff` when `beam_geometry` gets no `surface`. |
| `metrics`, `metric_weights` | `CoilFEMObjective.__init__` | Python tuple/list | Baked into the `_jit_vg` closure. |

### 1c. Caches

A cache is a stored result of a computation that could be redone. It has a
key and something that invalidates it. Dropping it changes speed, not results.
Two kinds:

- **DOF-dependent value caches:** `_J_cache`, `_grad_*`. Keyed by
  `_needs_update`, cleared by `recompute_bell` whenever any DOF changes.
- **Compilation caches:** `_jit_vg`, the per-coil jits, the jitted
  `beam_geometry` / `compute_weights`, `assemble_csr_values`, `_twist_jitted`.
  Keyed by pytree structure, shapes and dtypes; effectively never invalidated
  on this path, because the topology fixes all shapes.

Grey area: `fwd_pred` and `meshes` are `cached_property` caches mechanically
but lazy statics semantically. They do not depend on the DOFs and are never
invalidated. Their laziness matters only because the monolithic path never
touches `fwd_pred`.

Neither static nor cached: `support_geom` and `fe_geom` are per-iteration
work, computed once per trace and shared within that trace only. That is all
"forward-only cache" means in this document. `support_geom` in particular must
not be reused across the `custom_vjp` backward pass (section 9, item 1).

| Cache | Where | Keyed on | Invalidated by |
|---|---|---|---|
| `_jit_vg` compiled program | `objectives.py:205-209` | pytree structure / shapes / dtypes of `(cdofs, idofs, sdofs)` | never (shapes fixed by topology) |
| `_J_cache`, `_grad_curves`, `_grad_currents`, `_grad_support` | `objectives.py:212-216`, filled in `_compute` (249) | `_needs_update` flag | `recompute_bell` (224), i.e. any ancestor DOF change |
| `_jit_body_force_fns[i]`, `_jit_fe_geom_fns[i]` | `coil_fem.py:409-431` | `coil_idx` (static via `partial`) + shapes | never |
| jitted `beam_geometry`, `compute_weights`, `solve` | `beam_network.py:422-424, 705`; `beam_network_csr.py:136-140` | shapes; `coil_idx` static for `compute_weights` | re-jitted by `bind_coil_meshes` / CSR subclass |
| `assemble_csr_values` | `solvers/cudss.py:254` | `nnz_csr` static | never |
| `_twist_jitted` (RMF scan) | `geo/framed_curve_jax.py:239` | shapes | never |
| `_rect_sweep_points` | `meshing.py:374` | static mesh args | never |
| `fwd_pred` (`cached_property`; lazy static, see above) | `pipelines.py:67` | first access | never; never accessed on the monolithic path |
| `meshes` (`cached_property`; lazy static, see above) | `coil_fem.py:1124` | first access | never |

---

## 2. Bundle anatomy

| Bundle | Container | Static fields | Traced fields | Notes |
|---|---|---|---|---|
| `sdofs` | `dict` (some values ragged lists) | keys, list lengths (beam counts) | every array: `phis_start_cc`/`phis_end_cc` (list per CC group), `phis_start_cf`, `x_foundation` (list per coil), `phis_*_cs`, `thetas_orientation_*`, CSR: `phis_*_cr` `(n_base, n_beam_cr)`, `csr_curve_dofs`, cross-section dofs | Pytree structure is part of the `_jit_vg` cache key; adding a key retraces. |
| `CurveXYZFourierJAX` | registered pytree class | `quadpoints`, `order` (aux) | `dofs` | Rebuilt per iteration from `cdofs`. |
| `FramedCurveCentroidJAX` / `FramedCurveRMFJAX` | registered pytree class | frame type, quadpoints | curve dofs, RMF twist (scalar twist carried as child) | `with_dofs` rebuilds the frame once; `tree_unflatten` never reruns the scan. |
| `fe_geom` | tuple `(sg, jxw, vgj, pqp)` | - | all four | Threaded `_solve_all` -> body force / `set_params` (`_fe_geom` key) / metrics. Passed into `merged_solve` and its `_bwd`. |
| `support_geom` | `dict` | key set | endpoints, tangents, chord `L`, `gamma3` DCMs, `xi_start`, `xi_end`, `L_eff`; CSR adds `csr_points` | Forward-only cache. Zero cotangent. |
| `driver_params` | `dict` | key set | `mesh_points_by_coil`, `body_force_by_coil`, `stiffness_by_coil`, `curves_by_coil`, `support_dofs`, `fe_geom_by_coil`, `support_geom` | Driver input contract. |
| per-coil `params` | `dict` | key set | `points`, `body_force`, `support_k`, optional `_fe_geom`, optional `lam_q`/`mu_q`/`eps_th_q` overrides | Consumed by `set_params`. |
| `EndpointSpec` list | ragged Python list of `NamedTuple` | every coil-touching endpoint (`_endpoint_specs`) and CSR ring ends (`coil=-2`, `_csr_endpoint_specs`; with stellsym a second `tfm='flip_half'` spec per ring end): beam `b`, `coil_origin`, `j_local`, `node_side`, `coil`, `sign_x`, `tfm` | none | Topology-only; rebuilt per call, not cached. Endpoint position and `gamma3` are sliced from `geom` at use in `_clamp_weights_for_spec` by `(node_side, b)`, never by `tfm`. Never dedupe specs (the flip_half duplicate is a real spring). Ragged: the reason `support_values` / `coupling_values` are not jitted on their own. |
| `beam_endpoints` | `list[list[EndpointResult]]` per beam | `node_side`, `coil`, `tfm`, `is_foundation` (aux) | `w`, `r`, `jxw` | Output of `_endpoint_weights_and_r`; consumed by `_spring_stiffness_contributions` and `_assemble_rhs`. CF foundation ends are `EndpointResult`s with `coil=-1`, `is_foundation=True` (no `EndpointSpec`); loops indexing per-coil arrays by `coil` must skip them (a `-1` index would silently pick the last coil). |
| `_fwd` residuals | tuple | - | `bcd, sdofs, pts, bf, k, fe_geom, sol_flat, geom, V_merged` | Lives from forward until `_bwd` finishes. |
| `MonolithicStatic` | `@dataclass(frozen=True, eq=False)` | offsets, `n_*`, `has_cs/has_sc`, numpy `I/J` patterns, `nnz_csr`, `adjoint_reuses_K`, curve qps/orders | none | Mixed: `indptr`, `indices`, `coo_to_csr` are device arrays but constant; `solver_K` and `merged_solve` are callables. |
| `CuDSSSolver` | `eqx.Module` | `indptr`, `indices` (`static=True`), device id, `mtype_id`, `mview_id` | none | Holds native cuDSS state behind an immutable-looking handle (section 3). |
| objective `totals` | `dict` | metric names | scalar per metric | |
| `Derivative` | simsopt object | keys = Optimizables | numpy gradients | Built on the host after the jit. |

---

## 3. In-place mutation inventory

JAX code is normally pure. The items below are deliberate exceptions. The
per-iteration traced ones contradict the AGENTS.md rule "never store traced JAX
arrays on `self`"; they are inherited from the jax-fem `Problem` API, where
`set_params` mutating the problem is the idiomatic way to feed
`compute_residual_vars` / `compute_newton_vars`. Commit d73b4c6 (review,
"Philosophy 1") records this as accepted.

| **[M]** Target | Written by | When | Traced? | Why it is safe now | What breaks it |
|---|---|---|---|---|---|
| `problem.shape_grads`, `JxW`, `v_grads_JxW`, `physical_quad_points` | `LinearElasticity3D.set_params` (`problems/linear_elasticity.py:644-647`) | per coil per iter: forward assemble and again in `_bwd` constraint (`drivers.py:550`) | T | written and read inside the same trace | reading them after the trace, caching across iterations, interleaving two traces on one problem |
| `problem.selected_face_shape_grads[0]`, `physical_surface_quad_points[0]`, `nanson_scale[0]` | same (680-693) | same | T | list element mutation, same trace | same; also replacing the list object (jax-fem holds a reference) |
| `problem.internal_vars` | same (702) | same | T | same trace | same |
| `problem.V_jax` | `DeviceProblem.compute_newton_vars` (`problems/device_problem.py:80`) | forward assemble only | T | read immediately by `assemble_coo` return | reading it after `_bwd` (stale tracer) |
| CSR ring `problem` (all of the above) | `SupportBeamsCSR.support_values` -> `_csr_pipeline.assemble_coo` (`beam_network_csr.py:925`) | forward and `_bwd` | T | same trace | same |
| `CoilFEMObjective._needs_update`, `_J_cache`, `_grad_*` | `_compute` (249-263), `recompute_bell` (224) | host, per iter | no | host-side cache | splitting J and dJ caches again (section 10) |
| `CuDSSSolver` native state | spineax FFI | first call: analysis + factorization; later calls: refactorization + solve | hidden | state is per call-site, pattern fixed | changing the sparsity pattern without rebuilding the handle |
| `support` attributes + re-jit of `beam_geometry` | `bind_coil_meshes` (`beam_network.py:665-705`) | init, once | no | happens before any trace | calling it after the first trace (old jit closure captured stale metadata) |
| `problem.I`, `problem.J` (face blocks appended) | `custom_init` (`linear_elasticity.py:346-347`) | init, once | no | before `build_monolithic_static` reads them | building the merged pattern before the pipelines exist |
| `problem.phi_quad`/`uv_quad` on the mesh | `mesh.attach_ref_coords(problem)` (`pipelines.py:61`) | init, once | no | before first trace | |
| `fwd_pred`, `meshes` | `functools.cached_property` | first access | no | lazy, host side | accessing `fwd_pred` on the monolithic path builds an unused per-coil solver |

Not in-place (often mistaken for it): `.at[].set/add` (functional), the Sorted
`dphis -> phis` cumsum (host, returns new arrays), and `support_geom` (returned,
not stored).

Rules for new code:

- Return new per-iteration quantities; do not store them on `self` / `problem`.
- Do not read any **[M]** traced attribute outside the function that just wrote it.
- If you call `set_params` in a new place, call it right before the
  `compute_*` that consumes it, in the same trace.

---

## 4. Initialization order

```mermaid
flowchart TD
    classDef inplace fill:#f5a623,stroke:#c26a00,color:#000

    subgraph objInit ["CoilFEMObjective.__init__ (objectives.py:120-218)"]
        O1["normalise metrics / weights; store ctor args"]
        O2[["base_curves_jax: CurveXYZFourierJAX.from_simsopt; base_currents_jax"]]
        O3["CoilFEM(...)"]
        O4[["_vg = value_and_grad(_weighted_J, argnums=(0,1,2))"]]
        O5{"solver == cudss ?"}
        O6[["_jit_vg = jax.jit(_vg)"]]
        O7[["_jit_vg = _vg (eager)"]]
        O8[["caches: _needs_update=True, _J_cache, _grad_*"]]
        O9["Optimizable.__init__(depends_on=[coil_support])"]
    end

    subgraph femInit ["CoilFEM.__init__ (coil_fem.py:272-431)"]
        F1["validate coupling; broadcast mesh/problem options (remat_bs default True)"]
        F2[["material tables: winding pack, optional casing"]]
        subgraph perCoil ["per base coil (364-382)"]
            P1[["make_framed_curve -> FramedCurveMesh.from_options (topology fixed here)"]]
            P2[["ElasticPipeline -> LinearElasticity3D.custom_init: static COO I/J, exterior faces, face quadrature, Winkler surface maps, per-quad materials"]]
            P3["mesh.attach_ref_coords(problem)"]
            P4[["fwd_pred: lazy cached_property, NOT built"]]
        end
        F3["support.bind_coil_meshes(meshes) (385-386)"]
        F4{"support.is_coupled and coupling == monolithic ?"}
        F5{{"frozen dataclass MonolithicStatic = build_monolithic_static(...)"}}
        F6[["monolithic_static = None"]]
        F7[["_jit_body_force_fns[i] = jit(partial(_body_force_at_quads, i))"]]
        F8[["_jit_fe_geom_fns[i] = jit(recompute_fe_geometry closed over static problem arrays)"]]
    end

    subgraph bms ["build_monolithic_static (drivers.py:209-629)"]
        B1[["DOF layout: coil_dof_offsets, support_dof_offset"]]
        B2[["merged COO pattern: problem.I/J + support_pattern + coupling_pattern"]]
        B3{"solver == cudss and spineax importable ?"}
        B4[["symmetry claims -> weakest_symmetry -> mtype_id; adjoint_reuses_K"]]
        B5[["build_csr_pattern -> indptr, indices, coo_to_csr, nnz_csr; solver_K"]]
        B6[["define custom_vjp merged_solve (_fwd, _bwd)"]]
        B7[["warn; merged_solve = None (error deferred to solve time)"]]
    end

    MI1["[M] problem.I / problem.J append face blocks"]:::inplace
    MI2["[M] mesh.phi_quad, uv_quad"]:::inplace
    MI3["[M] support section metadata + re-jit beam_geometry"]:::inplace

    O1 --> O2 --> O3 --> F1 --> F2 --> P1 --> P2 --> P3 --> P4
    P2 -.->|writes| MI1
    P3 -.->|writes| MI2
    P4 --> F3
    F3 -.->|writes| MI3
    F3 --> F4
    F4 -->|yes| B1
    F4 -->|no| F6
    B1 --> B2 --> B3
    B3 -->|yes| B4 --> B5 --> B6 --> F5
    B3 -->|"no / import fails"| B7 --> F5
    F5 --> F7
    F6 --> F7
    F7 --> F8 --> O4 --> O5
    O5 -->|yes| O6 --> O8
    O5 -->|no| O7 --> O8
    O8 --> O9
```

Why this order:

1. **Meshes before the support binding.** `bind_coil_meshes` needs section sizes
   and framed-curve templates for beam surface-exit (`xi_start`/`xi_end`) and
   `L_eff`. Without it `L_eff` silently falls back to the centerline chord. It
   re-jits `beam_geometry` because the jitted closure captured the old (unbound)
   metadata.
2. **Pipelines and support pattern before `MonolithicStatic`.** The merged COO
   pattern concatenates `problem.I/J` (which `custom_init` extended with Winkler
   face blocks), `support.support_pattern()` and `support.coupling_pattern(...)`
   (which needs `surface_node_indices` from the pipelines).
3. **All host-side structure before any `jax.jit`.** CSR patterns
   (`lexsort`/`unique` over millions of nnz), solver handles and the
   `custom_vjp` closure are built once so the traced function only computes COO
   *values*. Before 281c8e6, `solve_monolithic` rebuilt all of it on every call,
   and the fresh `custom_vjp` identity made jit caching impossible
   (`git show 281c8e6:notes/OPTIMIZATION.md`, section 2).
4. **`_jit_vg` last.** It closes over `self.fem` and the metrics; nothing else
   depends on it.
5. **Eager build, deferred error.** `MonolithicStatic` is built eagerly in
   `__init__`; if cuDSS is unavailable it degrades to `merged_solve=None` with a
   warning, and `solve_monolithic` raises when a solve is attempted
   (`require_cuda_for_cudss`, then `NotImplementedError`). This lets a
   `CoilFEMObjective` pickled/JSON-saved on a GPU machine load on a CPU machine.
   History: 93757bb made the build lazy (first `J()`/`dJ()`); 73c77b4 moved the
   failure point into the build and solve instead, and the build is eager again.
6. **`fwd_pred` lazy.** The monolithic path never calls it, so it never builds a
   per-coil `CuDSSNewtonSolver` (the A5a review noted the wasted construction).

---

## 5. Per-iteration `dJ()` flowchart

### 5a. Monolithic cuDSS path (production)

```mermaid
flowchart TD
    classDef inplace fill:#f5a623,stroke:#c26a00,color:#000

    subgraph hostIn ["HOST (Python)"]
        H0["dJ() / J() -> _compute() (objectives.py:249)"]
        H1{"_needs_update ?"}
        HC[["return cached _J_cache / _grad_*"]]
        H2["_read_dofs(): simsopt graph (out of scope)"]
        H3{{"list cdofs / array idofs / dict sdofs"}}
    end

    H0 --> H1
    H1 -->|False| HC
    H1 -->|True| H2 --> H3

    subgraph JITVG ["JIT: jax.jit(value_and_grad(_weighted_J)) objectives.py:205-209 (only when solver == cudss)"]

        subgraph FWD ["Forward: CoilFEM.objective (coil_fem.py:919)"]
            E0("_expand_geometry: all_gammas, all_gammadashs, all_currents")
            E1{{"pytree list curves_jax_list = curves_from_dofs"}}
            subgraph JBG ["inner jit: support.beam_geometry"]
                E2{{"dict support_geom (forward-only cache)"}}
            end

            subgraph LOOP ["per base coil i (coil_fem.py:681-703)"]
                L1("pts_i = mesh_points_from_dofs (inner jit _rect_sweep_points, _twist_jitted RMF scan)")
                subgraph JFE ["inner jit: _jit_fe_geom_fns[i]"]
                    L2{{"tuple fe_geom_i = (sg, jxw, vgj, pqp)"}}
                end
                subgraph JBF ["inner jit: _jit_body_force_fns[i] (coil_idx static)"]
                    L3("B_self_quadrature")
                    subgraph CKPT ["jax.checkpoint: biot_savart scan body over source coils (remat_bs)"]
                        L4("B_ext at pqp")
                    end
                    L5("bf_i = J x (B_self + B_ext) + rho g")
                end
                subgraph JCW ["inner jit: support.compute_weights (coil_idx static)"]
                    L6("w_g_i, w_a_i at surface quads")
                end
                L7("k_i = k_clamp w_g + k_attachment w_a")
            end

            E3{{"dict driver_params"}}
            E4{"dispatch _solve_all (coil_fem.py:720-731)"}

            subgraph CVJP ["custom_vjp: merged_solve, forward rule _fwd (drivers.py:489-502)"]
                A1("surface quad pts + surface JxW per coil")
                A2("per coil: pipeline.assemble_coo(params)")
                A3("set_params + compute_newton_vars -> V_jax, load")
                A4a{{"beam_endpoints: per beam list of (EndpointSpec, dict w r jxw); CF foundation specs included"}}
                A4("support_values -> V_ss (NOT separately jitted)")
                A5("coupling_values -> V_cs, V_sc (NOT separately jitted)")
                A6("V_merged = concat; f_merged = concat(f_c, zeros(n_s))")
                subgraph JCSR ["inner jit: assemble_csr_values (nnz_csr static)"]
                    A7("csr_values")
                end
                S1((("LINEAR SOLVE 1: solver_K(f_merged, csr_values) forward cuDSS, analysis or refactorization + solve")))
                A8{{"tuple residuals (bcd, sdofs, pts, bf, k, fe_geom, sol_flat, geom, V_merged)"}}
            end

            U1("unpack: u_c_i = slice of sol_flat; u_s")
            MT("metrics per coil with cached sg, jxw; CSR ring member metrics")
            JJ("J = sum(w_m * metric_m)")
        end

        subgraph REV ["Reverse pass (value_and_grad)"]
            R0("metric VJP -> g_sol_flat")
            subgraph BWD ["custom_vjp backward rule _bwd (drivers.py:504-595)"]
                R1("csr_values from residual V_merged (no reassembly)")
                S2((("LINEAR SOLVE 2: adjoint, solver_K(g, csr) since K symmetric (adjoint_reuses_K); cuDSS refactorizes")))
                R2("jax.vjp(_merged_constraint) at -lambda")
                R3("constraint: curves rebuilt, beam_geometry RECOMPUTED from sdofs, per coil set_params + compute_residual_vars, support_values, coupling_values")
                R4("cotangents g_bcd, g_sdofs, g_pts, g_bf, g_k, g_fe_geom; g_geom = zeros")
            end
            R5("backprop through producers: k <- compute_weights <- support_geom; bf <- Biot-Savart (rematerialized), B_self; fe_geom, pts <- mesh sweep <- cdofs")
        end
    end

    M1["[M] problem.shape_grads, JxW, v_grads_JxW, physical_quad_points, face lists [0], nanson_scale[0], internal_vars"]:::inplace
    M2["[M] problem.V_jax"]:::inplace
    M3["[M] same problem attributes, overwritten under the backward trace"]:::inplace

    H3 -->|"enter outer jit"| E0
    E0 --> E1 --> E2 --> L1 --> L2 --> L3 --> L4 --> L5 --> L6 --> L7
    L7 --> E3 --> E4
    E4 -->|"coupled + monolithic"| A1
    A1 --> A2 --> A3 --> A4a --> A4 --> A5 --> A6 --> A7 --> S1 --> A8 --> U1 --> MT --> JJ
    A3 -.->|writes| M1
    A3 -.->|writes| M2
    JJ --> R0 --> R1 --> S2 --> R2 --> R3 --> R4 --> R5
    R3 -.->|writes| M3

    R5 -->|"leave jit: float(J), np.asarray(grads) = host sync"| H4

    subgraph hostOut ["HOST (Python)"]
        H4["store _J_cache, _grad_*; _needs_update = False"]
        H5["dJ: Derivative per curve, current.vjp, coil_support.flatten_grad"]
    end
    HM["[M] objective caches"]:::inplace
    H4 -.->|writes| HM
    H4 --> H5
```

Points the chart cannot show well:

- Everything inside `JITVG` becomes one XLA program. Inner jits only matter
  when the outer jit is absent (CPU path) or for eager calls such as `run()`
  and visualisation.
- The forward `merged_solve` is one call; `_fwd` (not the primal body) runs
  under `value_and_grad`. Both assemble the same way.
- `_merged_constraint` evaluates the **residual** `K(p) u - f(p)` at the fixed
  `sol_flat`; it never reassembles the Jacobian. Its VJP gives
  `-lambda^T dR/dp`.
- Gradients w.r.t. `pts`, `bf`, `k`, `fe_geom` leave the `custom_vjp` and flow
  through the outer tape into the producers in `_solve_all`. Support-DOF
  sensitivity enters two ways: through `k` (weights) on the outer tape and
  through `sdofs -> beam_geometry` inside the constraint.

### 5b. Uncoupled path (any solver) and CPU path

```mermaid
flowchart TD
    classDef inplace fill:#f5a623,stroke:#c26a00,color:#000

    C0["_compute (host)"] --> C1("objective: expand, per-coil pts, fe_geom, bf, k (same as 5a)")
    C1 --> C2{"support.is_coupled ?"}
    C2 -->|False| C3("solve_uncoupled: per coil pipeline.solve -> fwd_pred (lazy, built on first call)")
    C3 --> C4{"solver"}
    C4 -->|cudss| C5((("LINEAR SOLVE per coil: CuDSSNewtonSolver forward, single assemble + solve (is_linear)")))
    C5 --> C6((("LINEAR SOLVE per coil: adjoint, re-assembles Jacobian, Dirichlet-eliminated A = A^T")))
    C4 -->|"umfpack / other CPU"| C7((("LINEAR SOLVE per coil: jax-fem ad_wrapper forward + adjoint (host Newton loop)")))
    C3 -.->|writes| CM["[M] problem attributes via set_params"]:::inplace
    C2 -->|"True, solver != cudss"| CX["solve_monolithic raises NotImplementedError"]
```

On the non-cuDSS path `_jit_vg` is the **unjitted** `value_and_grad`, because
the CPU Newton loop does `float(...)` host syncs. The per-coil inner jits
(`_jit_fe_geom_fns`, `_jit_body_force_fns`, `beam_geometry`, `compute_weights`)
are what keep this path from re-tracing every call.

---

## 6. Large linear solves

| # | Solve | Where | Path | Matrix | Factorization | Notes |
|---|---|---|---|---|---|---|
| 1 | Monolithic forward `K u = f` | `drivers.py:499` (`_fwd`), 486 (primal) | coupled + monolithic + cuDSS | merged `[K_cc  K_cs; K_sc  K_ss]`, `n_total_dofs` | analysis + factorization on first call, refactorization afterwards (spineax `single_solve.cpp`) | `mtype` from weakest symmetry claim; `mview=FULL`. Inertia returned but discarded. |
| 2 | Monolithic adjoint `K lambda = g` | `drivers.py:508-515` (`_bwd`) | same | same `K` (symmetric) via `solver_K` + forward CSR; `solver_KT` only if `mtype == general` | **refactorizes** (spineax has no solve-only reuse) | Second-largest cost of `dJ`. |
| 3 | Uncoupled cuDSS forward | `solvers/cudss.py` `CuDSSNewtonSolver` | uncoupled + cuDSS | per-coil `K_cc` (Dirichlet-eliminated) | per call | Single assemble + solve; requires `is_linear`. |
| 4 | Uncoupled cuDSS adjoint | `solvers/cudss.py` `adjoint_solve` | same | same, `A^T = A` after symmetric elimination | refactorizes; **Jacobian reassembled** | |
| 5 | Uncoupled CPU | jax-fem `ad_wrapper` | uncoupled + umfpack etc. | per-coil | host | not jitted |
| - | `SupportBeams.solve` dense `jnp.linalg.solve(K_ss, f_s)` | `beam_network.py` | **not on the `dJ` path** | `K_ss` only | dense | Visualisation / standalone. `_solve_all` never calls `support.solve`. |

There are no other solves; `_merged_constraint` is a residual evaluation, not a
solve.

---

## 7. Solver split points (monolithic / staggered / uncoupled)

```mermaid
flowchart TD
    I0["CoilFEM.__init__ (coil_fem.py:388-400)"] --> I1{"support.is_coupled and coupling == monolithic ?"}
    I1 -->|yes| I2{{"frozen dataclass MonolithicStatic built"}}
    I1 -->|no| I3[["monolithic_static = None"]]
    I2 --> I4{"solver == cudss and spineax importable ?"}
    I4 -->|yes| I5[["merged_solve = custom_vjp closure"]]
    I4 -->|no| I6[["merged_solve = None (warning)"]]

    R0["_solve_all (coil_fem.py:720-731)"] --> R1{"support.is_coupled ?"}
    R1 -->|no| R2["solve_uncoupled (drivers.py:127)"]
    R1 -->|yes| R3{"coupling ?"}
    R3 -->|monolithic| R4["solve_monolithic (drivers.py:636)"]
    R3 -->|staggered| R5["solve_staggered: STUB, always NotImplementedError (drivers.py:179-202)"]
    R4 --> R6{"solver == cudss ?"}
    R6 -->|yes| R7["require_cuda_for_cudss (raises if no CUDA backend)"]
    R7 --> R8{"merged_solve is None ?"}
    R6 -->|no| R8
    R8 -->|yes| R9["NotImplementedError"]
    R8 -->|no| R10["merged_solve(...)"]
```

| Split point | Location | Behaviour |
|---|---|---|
| Build-time gate | `coil_fem.py:388-400` | `MonolithicStatic` only for coupled + monolithic. |
| Backend gate inside the build | `drivers.py:315-344` | Non-cuDSS or import failure -> `merged_solve=None`; the error is deferred (73c77b4). A future CPU monolithic backend would be another `elif` at 315. |
| Runtime dispatch | `coil_fem.py:720-731` | coupled+monolithic / coupled+staggered / uncoupled. `coupling` is silently ignored for an uncoupled `Support` (deliberate, be653dd). |
| Staggered stub | `drivers.py:179-202` | Always raises. Retired because block Gauss-Seidel has a marginal mode (`notes/PLANS.md`, "Staggered coupling is numerically unsound"). |
| Monolithic guards | `drivers.py:700-716` | CUDA check, then `merged_solve is None` -> `NotImplementedError`. |
| GPU assembly guard | `pipelines.py:181-185` | `assemble_coo` requires `gpu_assembly=True` (only set for cuDSS). |
| Linearity guard | `solvers/__init__.py:80-86` | cuDSS requires `problem.is_linear`. |
| Thermoelastic stub | `pipelines.py:196-209` | `ThermoElasticPipeline.solve` raises. |
| Lazy `fwd_pred` | `pipelines.py:67-75` | Monolithic never builds per-coil solvers. |

---

## 8. Chunking and memory

This is everything that chunks, scans, or rematerializes on the `dJ` path:

| Mechanism | Where | What it bounds | Configurable |
|---|---|---|---|
| `lax.scan` over **source coils** in `biot_savart`, body wrapped in `jax.checkpoint` | `magnetic.py:188-210`, flag `problem_options['remat_bs']` (default `True`, `coil_fem.py:141-147`) | Avoids materializing `(n_src, n_targets, n_quad, 3)`; with remat the backward recomputes `r`/`dB` per source instead of storing them for every source. | `remat_bs` on/off; no chunk size |
| jax-fem `split_and_compute_cell` cell batching, `num_cuts = 20` | `site-packages/jax_fem/problem.py:343-376` (third party) | Working set of vmapped cell Jacobian kernels during `compute_newton_vars` / residual. | No (hard-coded). `compute_face` is not chunked. |
| RMF `lax.scan` (double reflection), wrapped in `_twist_jitted` | `geo/framed_curve_jax.py:239-250` | Not a memory chunk; jitted so the scan lowers once per shape (eager re-lowering leaked compiled executables). | No |

Not chunked (known ceilings):

- Inside each Biot-Savart scan step, `vmap(at_one_target)` runs over **all**
  targets: peak per step is about `n_targets x n_quad x 3` (targets = all FEM
  quad points of one coil).
- Beam assembly vmaps (`_local_stiffness`, DCMs, skew blocks) and metric
  evaluation run over full arrays.
- No `lax.map`, `batch_size`, or chunked vmap exists in `src/coil_fem/`.
- No remat on `fe_geom`, body force as a whole, `V_merged`, or
  `_merged_constraint` (open tips 3, 6, 7 in `notes/MONOLITHIC_DJ_MEMORY_AUDIT.md`).

Why Biot-Savart is the thing that got chunked: commit 1af7903 removed cubic
interpolations believed to be the reverse-mode memory hog; 18276be / 2d4493a
then found that the real hog was Biot-Savart and added the remat option.

Memory ranking for monolithic + `SupportBeams` + cuDSS (from the audit,
updated for current code):

1. cuDSS factor of merged `K` (one workspace since 3803ca7; refactorized for
   the adjoint).
2. `V_merged` in the `custom_vjp` residual.
3. `shape_grads` / `fe_geom` on the outer tape (TET10 >> TET4).
4. `V_jax` per coil.
5. `bf`, `B_self`, `B_ext` `(n_cells, n_quads, 3)` on the outer tape.
6. `coupling_values` / `support_values` intermediates (`skew_sq (n_sel, n_fq, 3, 3)`).
7. `jax.vjp(_merged_constraint)` tape.
8. Metrics.

Measured scaling (`docs/perf.rst`, W7-X 5 coils, L40S, value+grad):

| ppp | JAX memory | JAX pool | cuDSS | Total peak | Eval time |
|---|---|---|---|---|---|
| 12 | 0.73 GB | 0.83 GB | 1.96 GB | 2.78 GB | 0.73 s |
| 18 | 1.80 GB | 2.69 GB | 3.62 GB | 6.31 GB | 2.17 s |
| 24 | 5.95 GB | 10.37 GB | 9.15 GB | 19.52 GB | 8.28 s |
| 30 | 12.33 GB | 18.75 GB | 18.85 GB | 37.60 GB | 28.34 s |

Allocator policy: cuDSS allocates its factorization **outside** XLA's pool.
Disable XLA preallocation and cap the pool with
`coil_fem.gpu_env.configure_gpu_memory()` (or `XLA_PYTHON_CLIENT_PREALLOCATE=false`,
`XLA_PYTHON_CLIENT_MEM_FRACTION`) before importing JAX; `solvers/cudss.py`
warns (`_PREALLOC_HINT`) otherwise. Memory policy is deliberately not set at
import time (`notes/SIMSOPT_CPU_FIX.md`).

---

## 9. Design decisions and invariants (do not break)

Each item: the rule, why, and where it was decided.

1. **Never freeze `beam_geometry` inside `_bwd`.** `_merged_constraint` must call
   `support.beam_geometry(curves, sdofs_in)`. Attachment DOFs enter
   `K_ss`/`K_cs`/`K_sc` almost entirely through endpoints, `gamma3` and `L_eff`;
   reusing the forward `geom` cuts `dK/dphi` and Taylor tests fail
   (`|dJh| >> FD`, L-BFGS stalls). Forward-only sharing is fine. For memory use
   `jax.checkpoint`, never a freeze. Sources: `drivers.py:523-541`,
   `coil_fem.py:662-666`, audit section 3F, AGENTS.md; fixed in 7ec45e0 after
   the freeze was introduced as an optimisation (section 10).
2. **`geom` cotangent is always zero.** Support-DOF gradients reach the
   coupling blocks through `sdofs -> beam_geometry` inside the constraint, not
   through the outer `geom` argument (`drivers.py:587-594`). Making it non-zero
   double-counts.
3. **The adjoint reuses `K` only because `K` is symmetric.** `adjoint_reuses_K`
   comes from the final `mtype_id` (`solvers/cudss.py:88-111`). Symmetry rests
   on the unified `k_attachment` modulus: with separate `k_tor != k_lin`,
   `K_ss`/`K_cs` were asymmetric (`||K_ss - K_ss^T|| ~ 1e-3`) and indefinite,
   `cond ~ 9e9` (cc1fbab, decision 6f46c92, implemented c35103e, `solver_KT`
   dropped in 3803ca7). Any new support or physics block must declare its
   `matrix_symmetry` honestly; `weakest_symmetry` takes the meet. Never
   auto-declare `'spd'` (definiteness depends on runtime clamp weights). Keep
   `mview_id = 0` (FULL): a wrong `symmetric` claim with FULL view silently
   solves the symmetrised matrix.
4. **`_jit_vg` is jitted only for `solver == 'cudss'`.** The CPU Newton loop
   has host syncs (`objectives.py:195-209`).
5. **`J()` and `dJ()` share one evaluation.** One `_needs_update` flag and one
   `value_and_grad` (6739b84, 2534631). Consequence: `J()` pays for the
   adjoint too. A forward-only `J()` would need a separate jitted function and a
   separate flag; that design existed before and caused double evaluation.
6. **Static structure lives in `MonolithicStatic`, values are traced.** Never
   rebuild CSR patterns, solver handles, or the `custom_vjp` closure per call
   (281c8e6). Never store traced arrays in it (frozen, `eq=False`).
7. **Pattern / values split for every block.** `support_pattern` /
   `coupling_pattern` are pure numpy and static; `support_values` /
   `coupling_values` return only traced values (e17ec8f; OPTIMIZATION.md
   section 2 found indices being built with `jnp` and pulled back to the host).
   A new `Support` must keep this split, and the value order must match the
   pattern order exactly.
8. **`support_values` and `coupling_values` are not jitted on their own.** The
   ragged `EndpointSpec` list breaks a standalone jit; they are covered by the
   outer jit (`beam_network.py:417-421`).
9. **`fe_geom` is computed once per coil and threaded everywhere** (body force,
   `set_params` via `_fe_geom`, `_bwd` constraint, metrics) (3803ca7,
   `coil_fem.py:683-703`, `1026-1033`). The metrics rely on `pts_i` being the
   exact array that produced `fe_geom`.
10. **In-place tracer writes on `problem`** (section 3) are accepted only within
    one trace. New per-iteration data must be returned, not stored.
11. **Face quadrature must integrate `k N_i N_j` exactly.** TET10 needs degree 4
    or the Winkler surface stiffness is rank-deficient
    (`linear_elasticity.py:296-311`). The TET4 surface quadrature fix is
    flagged IMPORTANT (d5763af). Do not revert the shared-main-diagonal tet
    split (`meshing.py:44-48`).
12. **RMF twist uses trigonometric interpolation and `_twist_jitted`.** C0
    linear interpolation gave a Taylor-test bias (`dJh/FD = 0.988`) because
    attachment angles sat on knots; the eager scan leaked compiled executables
    (`notes/RMF_FRAME_SMOOTHNESS.md`, 8208bea).
13. **`L_eff` / surface-exit chords are floored** (1e-3) so grazing chords stay
    finite under reverse-mode AD (`beam_network.py:726-727`); `xi_start` /
    `xi_end` are clipped so beams do not poke out the back of the coil
    (5b55cab).
14. **cuDSS linear fast path.** cuDSS requires `is_linear = True`; one assemble
    + one solve, no Newton loop and no host syncs (1f24e56 plan,
    `solvers/__init__.py:80-86`). A non-linear problem on this path would be
    silently wrong, hence the hard check.
15. **No Dirichlet elimination on the monolithic path.** Only Winkler springs
    (and the CF foundation `EndpointSpec`s, hard-clamped 6-DOF in
    `_spring_stiffness_contributions`) anchor the system. A
    support with too little grounding gives a singular `K` with no residual
    check; inertia is currently discarded (`drivers.py:483-486`).
16. **`clear_simsopt_cpu_pin()` stays the last line of `coil_fem/__init__.py`.**
    simsopt pins JAX to CPU on import; the cuDSS FFI then fails with an opaque
    `NOT_FOUND` (`notes/SIMSOPT_CPU_FIX.md`).
17. **Monolithic is the only coupled path.** Staggered was implemented
    (fb1ca8a), found non-convergent and not differentiable under `jax.grad`
    (e7871ea, e282445), and retired (c35103e, d73b4c6). The cost: one factor
    over all coils (no per-coil parallelism, no multi-GPU in spineax).
18. **Never change a static after the first trace without re-jitting its
    consumers.** Compiled programs keep the values they captured (see 1b).
19. **`EndpointSpec` is the only source of endpoint static data.** Every
    endpoint, including CF foundations (`coil=-1`) and CSR ring ends
    (`coil=-2`), comes from `_endpoint_specs` / `_csr_endpoint_specs`. The
    traced side is a plain dict `{'w','r','jxw'}` paired with its spec, so
    no bundle mixes static and traced fields. Negative `coil` sentinels are
    valid Python list indices: any loop that indexes per-coil arrays by
    `spec.coil` must skip `spec.is_foundation` (`coupling_values` does;
    `_clamp_weights_for_spec` raises).

Known duplicate work (kept or open, not bugs):

- Surface quad points and surface `JxW` are computed in `_support_weights` and
  again in `_assemble_merged_values` and `_bwd`.
- `set_params` recomputes surface (face) geometry even when `_fe_geom` is given.
- `beam_geometry`, `support_values`, `coupling_values` (and for CSR the ring
  `assemble_coo`) run again in `_bwd`: required for item 1.
- The adjoint refactorizes `K` (spineax has no solve-only phase).

---

## 10. Back-and-forth timeline

Decisions that were reversed at least once. Before changing any of these,
read the commit that reversed it.

| Topic | First state | Reversal | Current rule |
|---|---|---|---|
| Monolithic static structure | rebuilt every `solve_monolithic` call (pre-281c8e6) | built once at construction (281c8e6) | section 9 item 6 |
| `MonolithicStatic` timing | eager in `__init__` | lazy on first `J()`/`dJ()` so `simsopt.load` works without the solver (93757bb) | eager again, error deferred into the solve (73c77b4) |
| `geom` in `_bwd` | recomputed | frozen in residuals as a "geometry recompute saving" (`git show 281c8e6:notes/OPTIMIZATION.md`, "Completed" table) | recompute required, zero cotangent (7ec45e0) |
| Adjoint factor | separate `solver_KT` on `K^T` | - | reuse `solver_K` when symmetric (3803ca7) |
| Attachment springs | separate `k_lin`, `k_tor` | measured asymmetry / indefiniteness (cc1fbab) | single `k_attachment` (6f46c92, c35103e) |
| Winkler modulus location | `problem_options['winkler_k']` | kept mandatory, never defaulted from `k_lin` (dbc3751) | `k_clamp` on `Support` (ea0672f) |
| Coupled driver | staggered (block Gauss-Seidel + Aitken + IFT `custom_vjp`) recommended in `SUPPORT_PLANS.md` | non-convergent, `jax.grad` broke | retired stub; monolithic only |
| `fe_geom` in monolithic | recomputed inside `assemble_coo` and `_bwd` | - | threaded through `merged_solve` (3803ca7) |
| `J` / `dJ` caching | independent `_needs_J` / `_needs_dJ`, `J()` intended forward-only | audit: `J()` then `dJ()` ran twice | single `_needs_update`, one `value_and_grad` (6739b84, 2534631) |
| Reverse-mode memory | cubic interpolations removed (1af7903) | real culprit was Biot-Savart | `remat_bs` checkpointed scan (18276be) |
| RMF frame | C0 interpolation, eager scan | Taylor bias, executable leak | trig interpolation, `_twist_jitted` (8208bea) |
| Newton loop on cuDSS | iterative with `float()` syncs | double assembly for a linear problem | `is_linear` single solve (1f24e56 plan) |
| `Support.coo` | one method returning I, J, V | indices traced, host round-trips | `support_pattern` + `support_values` (e17ec8f) |
| Endpoint bundles | `EndpointSpec` (static) plus `EndpointResult` (traced arrays plus duplicated static fields, custom pytree); foundations built in a separate loop | static fields duplicated across two classes | `EndpointSpec` frozen dataclass covers foundations; traced data is `(spec, dict)` (section 9 item 19) |

---

## 11. Stale documentation warnings

These sources contradict the current code; trust the code.

| Source | Claim | Current code |
|---|---|---|
| `notes/MONOLITHIC_DJ_MEMORY_AUDIT.md` 3C, 4 (item 1), 5 | two cuDSS factors (`solver_K` + `solver_KT`) | `solver_KT` built only if `mtype == general`; default symmetric reuses `solver_K` (3803ca7) |
| audit 3D, 3E.2, tip 4 | `fe_geom` not passed into `merged_solve`; `set_params` recomputes volume geometry | passed in forward and `_bwd` (`drivers.py:426-434`, 545) |
| audit 3E.1, tip 9 | `beam_geometry` computed twice in the forward pass | shared forward via `support_geom`; recomputed only in `_bwd` (required) |
| audit 5, tip 5 | separate `_needs_J` / `_needs_dJ`, `J()` then `dJ()` runs twice | single `_needs_update` (6739b84) |
| audit tip 3 | nothing is checkpointed | Biot-Savart scan body is checkpointed (`remat_bs`) |
| `docs/developers/support_structure.rst` ("Monolithic coupling") | the forward factorization is reused for the backward pass | the same handle is reused but cuDSS refactorizes on every call |
| deleted `notes/OPTIMIZATION.md` (in 281c8e6) | "Save `geom` in `_fwd` residuals" listed as done | reverted; see section 9 item 1 |
| `notes/PLANS.md`, `SUPPORT_PLANS.md`, `THERMO_SUPPORT_ARCHITECTURE.md` | `winkler_k`, `support_attach`, `FixedSupport`, `coo()` | obsolete names (files carry banners) |

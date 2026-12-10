# AGENTS.md

Guidance for AI coding agents working on the **coil-fem** repository.

## Environment Setup

- **Conda env:** `rod` (Python 3.12). Activate with `conda activate rod`.
- **Install:** `pip install -e ".[dev]"` (editable, with test/notebook extras).
- **Optional extras:** `pip install -e ".[docs]"` (Sphinx).
- **simsopt** is installed from a local editable checkout at `../simsopt` — it is *not* declared in `pyproject.toml`.
- **stellcoilbench** is installed from a local editable checkout at `../stellcoilbench`.

### GPU cuDSS solver extra (`.[cudss]`)

The `cudss` extra installs the GPU sparse direct solver stack (spineax +
NVIDIA cuDSS) used by `problem_options={'solver': 'cudss'}`. Because spineax
compiles CUDA at install time, it needs a real `nvcc` and `--no-build-isolation`:

```bash
# 1. A real nvcc matching the CUDA 12.9 runtime. The pip `nvidia-cuda-nvcc-cu12`
#    wheel ships only `ptxas`, so install nvcc via conda:
conda install -c conda-forge cuda-nvcc=12.9.86

# 2. Build spineax against the installed jaxlib/XLA headers and install the extra:
pip install --no-build-isolation -e ".[cudss]"
```

Caveats:

- `--no-build-isolation` is required (spineax's CMake locates the installed
  `jaxlib`/XLA FFI headers; an isolated build env would not have them).
- `nvidia-cudss-cu12` is pinned `<0.8`. cuDSS 0.8 is a breaking API change
  (`cudaDataType_t` → `cudssDataType_t`, plus a new `offsetType` argument to
  `cudssMatrixCreateCsr`) that spineax does not yet support. Do not let it
  upgrade to ≥0.8 or the build will fail to compile.
- `spineax` is pulled from `git+https://github.com/johnviljoen/spineax.git`
  (not on PyPI under that name), so the project is not PyPI-publishable as-is.

## Running Tests

```bash
pytest                                    # full suite
pytest tests/test_kirchhoff.py            # single file
pytest tests/test_kirchhoff.py::test_name # single test
```

pytest is configured via `[tool.pytest.ini_options]` in `pyproject.toml` with `testpaths = ["tests"]`.

## Project Layout

```
src/coil_fem/                  # main package (Hatchling src-layout)
  __init__.py                  # re-exports CoilFEM, biot_savart, B_self_quadrature, lorentz_body_force
  coil_fem.py                  # CoilFEM — differentiable FEM pipeline container
  magnetic.py                  # B-field helpers (biot_savart, B_self_quadrature) + lorentz_body_force
  metrics.py                   # Von Mises / strain metrics on FEM solutions
  meshing.py                   # Fixed-topology tet meshing (rectangle/disk/gmsh-section sweep, curved-sided TET10)
  pipelines.py                 # ElasticPipeline / ThermoElasticPipeline — per-coil FEM state
  problems/                    # FEM Problem subpackage
    __init__.py                # re-exports LinearElasticity3D, DeviceProblem (+ elasticity helpers)
    linear_elasticity.py       # LinearElasticity3D — JAX-FEM Problem subclass; itc_strain thermal eigenstrain; Winkler surface BC
    device_problem.py          # DeviceProblem — JAX device-assembly Problem subclass
    heat_conduction.py         # HeatConduction3D stub (future thermoelastic coupling)
  presets/                     # Named material / cross-section factory helpers
    __init__.py
    cross_section_fns.py       # solid/hollow circle & rectangle section factories
  io/                          # I/O helpers
    __init__.py                # namespace only; no re-exports
    _export.py                 # parallel per-beam weld+trim stage, welds fused into coil_big per coil image; STEP / conforming TET10 VTU export (CoilFEMObjective.export)
    _export_hull_v1.py         # mothballed hull/toe exporter, kept for reference only
  geo/                         # Curve geometry and symmetry subpackage
    __init__.py                # re-exports CurveXYZFourierJAX, framed curves, symmetry helpers
    curve_jax.py               # CurveXYZFourierJAX — JAX pytree, simsopt interop
    framed_curve_jax.py        # FramedCurveCentroidJAX / FramedCurveRMFJAX
    symmetries.py              # Stellarator symmetry expansion (pure JAX)
    coupling/                    # Support structure coupling subpackage
    __init__.py                # re-exports Support, SupportBeams, SupportBeamsCSR, drivers
    supports.py                # Support (concrete grounded Winkler/Robin BC)
    beam_network.py            # SupportBeams — bisymmetric beam-network support (coil-coil + coil-foundation)
    beam_network_csr.py        # SupportBeamsCSR — central support ring + coil-to-CSR beams
    drivers.py                 # solve_uncoupled, solve_monolithic (cuDSS); solve_staggered retired
  simsopt/                     # simsopt Optimizable interop subpackage
    __init__.py                # re-exports CoilFEMObjective, CoilSupport*, CSR* objectives
    objectives.py              # CoilFEMObjective + beam/CSR geometric constraints
    objectives_geo.py          # LSE soft-min clearance and max curvature squared
    sorted_dphis.py            # Incremental dphis* ↔ phis* codecs for Sorted classes
    coil_support.py            # CoilSupport base + k_clamp helpers
    coil_support_fixed.py      # CoilSupportFixed, TopBottom, FixedSorted
    coil_support_beams.py      # CoilSupportBeams, CoilSupportBeamsSorted
    coil_support_beams_csr.py  # CoilSupportBeamsCSR, CoilSupportBeamsCSRSorted
  solvers/                     # Optional GPU solver subpackage
    __init__.py
    cudss.py                   # GPU sparse direct solver (spineax + NVIDIA cuDSS)
pyproject.toml                 # Hatchling build, deps, pytest config
examples/                      # Runnable workflow scripts
docs/                          # Sphinx documentation (conf.py, RST, tutorials)
tests/                         # pytest tests
data/                          # Coil geometry files (gitignored)
```

## Key Dependencies

| Package | Purpose | Notes |
|---------|---------|-------|
| `jax >= 0.6.2` | Autodiff, JIT, vmap | Core dependency |
| `lineax` | Differentiable linear solvers | Core dependency |
| `simsopt` | Magnetic forces, coil geometry | Local source `../simsopt`, not in pyproject.toml |
| `jax-fem` | FEM analysis | Core dependency |
| `meshio` | Mesh I/O | Core dependency |

## Coding Conventions

### Imports and Style

- Use `from __future__ import annotations` for deferred type evaluation in modules that need forward references.
- Prefer `jax.numpy as jnp` for traced numeric code; use bare `numpy` only for compile-time constants (mesh connectivity tables, etc.).
- Type hints: use `jax.Array | float` union style for function signatures.

### JAX Patterns

- **Pytrees:** Register custom classes with `@jax.tree_util.register_pytree_node_class` and implement `tree_flatten` / `tree_unflatten`. Traced leaves are arrays; static data (e.g. `order`) goes in `aux_data`.
- **JIT/vmap:** Use `jax.jit` and `jax.vmap` for vectorized operations. Prefer `functools.partial` for binding static args.
- **Optional heavy deps:** Guard imports with `try/except ImportError` and set a `_HAS_*` sentinel if a dependency is truly optional.

### Docstrings and Comments

#### Module docstrings

Every `.py` file must start with a module docstring. Format: one-sentence summary on the opening `"""` line, followed by an optional short paragraph (≤3 sentences) of **user-facing** context — what the module provides and when to use it. No internal design rationale, no change history, no step-by-step descriptions of the implementation.

```python
"""Structured volume meshes for coil cross-sections.

Sweeps a rectangular or disk cross-section grid along a framed curve to
produce a ``FramedCurveMesh`` (TET4 or TET10) used by :class:`~coil_fem.CoilFEM`.
"""
```

#### Function and class docstrings

Use **NumPy style** throughout. The one-line summary goes on the same line as the opening `"""`. Use `Parameters`, `Returns`, `Raises`, `Notes`, and `Examples` sections as needed. Include math with `.. math::` for Sphinx rendering.

```python
def foo(x: jax.Array, scale: float = 1.0) -> jax.Array:
    """One-line summary of what the function does.

    Optional 1-2 sentence extended description.

    Parameters
    ----------
    x : jax.Array, shape (N, 3)
        Description of x.
    scale : float
        Description of scale (default 1.0).

    Returns
    -------
    jax.Array, shape (N, 3)
        Description of return value.

    Raises
    ------
    ValueError
        When x has the wrong shape.
    """
```

Private helpers (names starting with `_`) only need a one-line summary.

#### What to keep out of docstrings

- No descriptions of prior implementations ("This replaces the former …").
- No internal design rationale ("Why this class exists", "Design notes", "Path C", numbered pipeline steps). Move these to inline comments if they are genuinely needed by a maintainer reading the code.
- No architecture "brags". The docstring goal is to help the **user** understand the API, not to explain how clever the implementation is.

#### Section headers in code

All inline section-divider comments use the `# ===` style:

```python
# ============================================================================
# Section Name
# ============================================================================
```

Do **not** use `# ── Title ──────`, `# --- Title ---`, `# ---- # Title # ----`, or `# ---\n# Title\n# ---` variants.

### Module Scope

- `__init__.py` re-exports `CoilFEM`, `biot_savart`, `B_self_quadrature`, `lorentz_body_force`. Other modules are imported by explicit submodule path (e.g. `from coil_fem.meshing import FramedCurveMeshRectangle`, `from coil_fem.geo import CurveXYZFourierJAX`).
- simsopt interop lives in `coil_fem.simsopt` — keep pure-JAX code simsopt-free where possible.

### Static vs. traced container convention

Two kinds of data bundles appear in this codebase; use the correct container for each.

**Traced bundles** (vary per optimisation step, flow through JAX autodiff):
- Use plain `dict` or `NamedTuple`.  Both are JAX pytrees.
- Example: `geom` dict returned by `SupportBeams.beam_geometry(curves_jax, support_dofs, surface=None)` contains endpoint positions, lengths, DCMs, the beam coordinates of the centerline footprints `xi_start` / `xi_end`, and the free length `L_eff` — all traced arrays. Each centerline footprint is the chord projection of the endpoint's `w_attach · JxW`-weighted surface centroid; the coil surface comes from `surface` (passed by the solve paths) or from the pipelines bound via `bind_coil_meshes(pipelines)`, else `(0, 1, L)`.
- Example: `support_dofs` passed to solvers and metrics.
- **Never freeze `beam_geometry` in the monolithic constraint VJP** (nested `merged_solve` `_bwd` inside `build_monolithic_static` in `coupling/drivers.py`). Attachment DOFs (`phis_*`, etc.) enter `K_ss`/`K_cs`/`K_sc` through that geom; freezing it breaks `dJ` / Taylor tests. Forward-only geom sharing in `_solve_all` is fine; for memory use `jax.checkpoint`/remat, not a freeze.

**Static bundles** (fixed at construction, never traced):
- Use `@dataclasses.dataclass(frozen=True, eq=False)`.  The `eq=False` flag prevents JAX from treating the dataclass as a pytree leaf during hashing; the `frozen=True` flag enforces immutability.
- Example: `MonolithicStatic` in `coupling/drivers.py` — holds CSR patterns, cuDSS solver handles, and the pre-built `merged_solve` callable.
- **Never store traced JAX arrays on `self`.**  Traced values must always be passed as arguments so that JAX's tracing and autodiff machinery can see them.
- `build_monolithic_static(...)` in `coupling/drivers.py` is the canonical construction entry point for the monolithic static bundle; `CoilFEM.__init__` calls it once when `coupling == 'monolithic'` and `support.is_coupled`. Only `solver == 'cudss'` fills `merged_solve`; other solvers leave it `None` and `solve_monolithic` raises.

## Build and Packaging

- **Build system:** Hatchling (`pyproject.toml`).
- **Wheel contents:** `src/coil_fem` only.
- **No CI/CD** workflows are configured in-repo.
- **Sphinx docs:** Build with `make html` from `docs/`. API stubs in `docs/api/generated/` are gitignored; `autosummary_generate = True` in `docs/conf.py` recreates them on each build (required for Read the Docs).
- **Read the Docs:** Import the Git repository at [readthedocs.org](https://readthedocs.org), point the **configuration file** to `.readthedocs.yaml` at the repo root, and use the default **Sphinx** documentation type. The config installs `pip install -e ".[docs]"` and builds HTML from `docs/conf.py`. After the first successful build, set the project **canonical URL** in the RTD admin panel if you use a custom domain.

## Working with the Codebase

- Before editing a module, read it to understand existing patterns and public API.
- Tests should go in `tests/` following `test_<module>.py` naming.
- Do not commit data files (covered by `.gitignore`: `data/`, `*.npy`, `*.npz`, `*.h5`).
- Do not commit Jupyter checkpoints or build artifacts.
- When adding new modules, consider whether they need an optional-dependency guard.

## Support Structure Architecture

The coupling between coil FEM and support structures is split across three layers.

### Beam–coil terminology

Use these terms in code, docstrings, and comments. Never call a point on the beam a "station".

- **footprint** — the intersection of the beam with the coil surface (the `w_attach`-weighted surface patch).
- **centerline footprint** — the intersection of the beam centerline with the coil exterior.
- **beam coordinate** `ξ ∈ [0, 1]` — position along the beam chord, `0` at node 1 and `1` at node 2; the point itself is the "point on the beam at `ξ`".
- `xi_start` / `xi_end` — the beam coordinates of the centerline footprints, computed as the chord projection of the footprint's `w_attach · JxW`-weighted centroid.
- **free-span ends** — the trimmed span edges used by `BeamCurveDistance`.

### `Support` base class (`coupling/supports.py`)

`Support` is the concrete base class all support models extend:

| Method | Required | Description |
|--------|----------|-------------|
| `is_coupled` | property | `True` when the support has its own DOFs |
| `solve(inputs)` | default=`{}` | Advance support state; coupled subclasses return dict with `'u_s'` |
| `compute_weights(coil_idx, surf_pts, curves_jax, dofs)` | default | Returns `(w_g, w_a)` grounded-clamp and beam-attachment weights; `curves_jax` is the full list of all base-coil curves |
| `stiffness(w_g, w_a)` | concrete | Per-point Winkler stiffness `k_clamp*w_g + k_attachment*w_a` [N/m³] |
| `coupling_pattern(coil_dof_offsets, support_dof_offset, surface_node_indices_by_coil)` | default=empty | Static numpy I/J index arrays for K_cs / K_sc coupling blocks |
| `coupling_values(curves_jax, sdofs, surf_pts_by_coil, surf_interp_by_coil=None, *, jxw_by_coil, geom)` | default=empty | Traced V arrays for K_cs / K_sc coupling blocks |
| `support_pattern()` | default=empty | Static local COO I/J for K_ss (cached globally as `I_ss_pat`/`J_ss_pat` on `MonolithicStatic`) |
| `support_values(curves_jax, sdofs, surf_pts, *, geom, jxw_by_coil)` | default stub | Traced COO V for K_ss |
| `n_support_dofs` | attribute | Required when `is_coupled=True` |
| `k_clamp` | property | Grounded Winkler modulus [N/m³] (constructor arg) |
| `k_attachment` | property | Beam-attachment modulus [N/m³]; base returns `0.0` |

`Support` is the built-in uncoupled (grounded) support (`is_coupled=False`): it holds attachment points at zero displacement through a Winkler spring field whose spatial distribution is controlled by optional `fixed_clamp_fns` callable(s).  Construct with `Support(k_clamp=...)`.

### `SupportBeams` (`coupling/beam_network.py`)

`SupportBeams` extends `Support` with a bisymmetric beam-network model.  It overrides `compute_weights`, `coupling_pattern`, `coupling_values`, `support_pattern`, `support_values`, and `solve`.

Key constructor arguments (all static; set once at construction):

- `n_beam_cc`, `n_beam_cf` — beam counts. CC beams have one entry per CC *group*: `n_base + 1` when `stellsym=True` (the extra last entry is the coil-0 `phi = 0` wrap group), else `n_base`. CF beams have one entry per base coil.
- `i_beam_cs`, `s_beam_cs` — optional stellarator-symmetric inter-coil (CS) topology (`stellsym=True` only). `i_beam_cs` is a list of `(i0, i1)` coil-index pairs; `s_beam_cs` is a same-length list of bools (`True` → `flip` about φ=0, `False` → `flip_half` about φ=π/nfp). Each entry is one master beam from `base_coil[i0]` to `Q(base_coil[i1])`; partners are not assembled. Default `None` (no CS beams). Not supported on `SupportBeamsCSR`.
- `E`, `nu` — Young's modulus and Poisson's ratio.
- `cross_section_fn(support_dofs) -> (A, Iy, Iz, J)` — cross-section properties.
- `attachment_fn(surface_pts_beam_frame, dofs, sign_x, beam_options) -> weights` — selects coil surface points for coupling.
 - `surface_pts_beam_frame`: `(N, 3)` — query points in the beam's local frame, origin at the endpoint, computed as `(pts − x_endpoint) @ Gamma_3` (column 0 is the true beam tangent).  During solves, `pts` are surface **quadrature** points `(n_surface_quads, 3)`; during visualisation they may be surface node positions.
 - `sign_x`: `True` at the node-1 end (beam extends toward `+x_local`), `False` at node-2.
- `k_attachment` — unified spring stiffness for endpoint-to-mesh coupling (translational and torsional) [N/m³].
- `fixed_clamp_options` — must contain `'k_clamp'` whenever `fixed_clamp_fns` is given.

Optimisable quantities live in `support_dofs` (passed at solve time, never stored):

- `phis_start_cc`, `phis_end_cc` — attachment angles for CC beams: per-group lists, entry `g` of shape `(n_beam_cc[g],)` (`n_base + 1` entries when `stellsym=True`, else `n_base`).  When `stellsym=True`, `phis_end_cc` is descending on the two wrap groups (`flip_half` / `flip`) so that `phi_end[j] = 1 - phi_start[j]`; :class:`~coil_fem.simsopt.CoilSupportBeamsSorted` stores those ends as nonnegative `dphis_end_cc` that walk backward from `phi = 1`.
- `phis_start_cs`, `phis_end_cs` — attachment angles for CS beams when present: flat arrays of shape `(n_beam_cs,)`. Defaults place each start at the start-coil inboard midplane (among `r < r_center`, closest `z` to the coil centre) and set `phi_end = 1 - phi_start`. Sorted keeps these as absolute `phis_*` (not `dphis`), boxed to each seed ± 0.5.
- **Note:** `params['support_k']` is the per-surface-quad stiffness [N/m³] (`(n_surface_quads,)`), obtained via `pipeline.surface_quad_points(pts)` → `support.compute_weights` → `support.stiffness`.
- `phis_start_cf` — attachment angles for CF beams: per-coil list, entry `i` of shape `(n_beam_cf[i],)`.
- `x_foundation` — foundation anchor positions for CF beams: per-coil list, entry `i` of shape `(n_beam_cf[i], 3)`.
- `thetas_orientation_cc`, `thetas_orientation_cf`, `thetas_orientation_cs` — cross-section roll angle per beam as a fraction of a turn in ``[0, 1]`` (CC/CF ragged lists; CS flat `(n_beam_cs,)`); applied as ``2π · θ`` in Rodrigues.

### `SupportBeamsCSR` (`coupling/beam_network_csr.py`)

`SupportBeamsCSR` extends `SupportBeams` with a one-field-period central support ring (CSR) and coil-to-CSR (CR) beams. The ring lives in the `K_ss` block; `CoilFEM` needs no solve-path changes.

- `n_beam_cr` — scalar int (same CR count on every coil). A sequence is rejected.
- CR attachment DOFs are rectangular arrays of shape `(n_base, n_beam_cr)`: `phis_start_cr`, `phis_end_cr`, `thetas_orientation_cr`. CR ends sit on the CSR centerline. CC/CF keys stay ragged lists.
- `phis_end_cr` are angles around the CSR (not on the coil). Sorted encoding increments them along the **coil** axis: `phis_end_cr[i, j] = sum_{k<=i} dphis_end_cr[k, j]`. Other `phis*` still increment along the beam axis.
- `csr_curve_dofs` — `CurveRZFourierJAX` coefficients for the ring centreline.

### Solver drivers (`coupling/drivers.py`)

Module-level drivers used when `support.is_coupled=True`:

- **`build_monolithic_static`** — Host-side construction of `MonolithicStatic` (layout, optional cuDSS handles, nested `custom_vjp` `merged_solve`). Called once from `CoilFEM.__init__`.
- **`solve_monolithic`** — Assembles a single merged block matrix `[K_cc | K_cs; K_sc | K_ss]` and solves it with cuDSS in one shot.  Raises `NotImplementedError` when `static.merged_solve is None` (i.e. `solver != 'cudss'`).
- **`solve_staggered`** — **Retired**; raises `NotImplementedError`. Use `coupling='monolithic'` with `solver='cudss'`.

### `CoilFEM` dispatch

`CoilFEM.__init__` accepts a `coupling='staggered'|'monolithic'` keyword (default `'monolithic'`). When coupled + monolithic it builds `self.monolithic_static` via `build_monolithic_static`. The internal `_solve_all` helper:

1. Builds per-coil mesh points, body forces, and Winkler stiffnesses via `support.stiffness(*support.compute_weights(...))`.
2. Dispatches to `solve_monolithic` when `support.is_coupled=True` and `coupling == 'monolithic'` (staggered raises at solve time).
3. Falls back to an independent per-coil loop when `support.is_coupled=False`.

`support` is a required `CoilFEM` argument.  Both moduli (`k_clamp`, `k_attachment`) live on `Support`; `problem_options` no longer carries a Winkler modulus.

### simsopt interop (`simsopt/coil_support*.py`)

`CoilSupport` is the simsopt `Optimizable` base class that holds `base_coils`, `nfp`, `stellsym`, and the `Support` instance.  Concrete subclasses include `CoilSupportFixed` / `TopBottom`, `CoilSupportBeams`, and `CoilSupportBeamsCSR` (plus `*Sorted` variants).  `CoilFEMObjective` takes a single `CoilSupport` as its primary argument.

Sorted classes store incremental `dphis*` DOFs. The codecs live in `sorted_dphis.py`: most keys `cumsum` along the last (beam) axis; `dphis_end_cr` `cumsum`s along the coil axis of the `(n_coil, n_beam_cr)` array. First-increment box bounds follow the same axis choice (beam 0 vs coil 0).

### Adding a new `Support` subclass

1. Subclass `Support` (to inherit the `fixed_clamp_fns` weight logic); pass `k_clamp` to `super().__init__`.
2. Set `is_coupled = True` (property) and declare `n_support_dofs` and `k_attachment`.
3. Implement `solve(inputs) -> {'u_s': ...}` using any JAX-compatible solver.
4. Override `compute_weights` to return `(w_g, w_a)` per-surface-quad weight fields.
5. Implement `coupling_pattern` and `coupling_values` to return the static COO indices and traced V values for the off-diagonal K_cs / K_sc coupling blocks (used by the monolithic driver).
6. Implement `support_pattern` and `support_values` to return the static local COO indices and traced V values for the support-local K_ss block (used by the monolithic driver).
7. Add tests in `tests/test_<subclass>.py`.

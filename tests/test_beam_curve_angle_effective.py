"""Checks for the BeamCurveAngleEffective absorbed-length penalty."""

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

simsopt = pytest.importorskip("simsopt")

from simsopt.field import Coil, Current                       # noqa: E402
from simsopt.geo import create_equally_spaced_curves          # noqa: E402

from coil_fem.simsopt import (                                # noqa: E402
    BeamCurveAngleEffective,
    CoilSupportBeams,
)

WIDTHS = (0.3, 0.4)
D = math.hypot(*WIDTHS)
S_MIN = math.cos(math.pi / 6)
L = 2.0


def _make_coil_support():
    """A 2-coil, nfp=2, stellsym beam support with one CC and one CF beam each."""
    curves = create_equally_spaced_curves(
        2, 2, stellsym=True, R0=1.0, R1=0.5, order=2, numquadpoints=32,
    )
    return CoilSupportBeams(
        base_coils=[Coil(c, Current(1e5)) for c in curves],
        nfp=2,
        stellsym=True,
        beam_options={
            'n_beam_cc': 1, 'n_beam_cf': 1, 'E': 200e9, 'nu': 0.3,
            'cross_section_type': 'solid_circle', 'attachment_type': 'direct',
        },
        r_beam=0.05,
    )


def _geom(xi_start, xi_end):
    """Synthetic ``beam_geometry`` with only the keys the penalty reads."""
    n = len(xi_start)
    return {
        'L': jnp.full(n, L),
        'xi_start': jnp.asarray(xi_start, dtype=float),
        'xi_end': jnp.asarray(xi_end, dtype=float),
    }


@pytest.fixture(scope="module")
def setup():
    cs = _make_coil_support()
    _, beam_type = cs.support.beam_labels()
    return cs, np.asarray(beam_type)


def test_rejects_bad_arguments(setup):
    cs, _ = setup
    with pytest.raises(ValueError):
        BeamCurveAngleEffective(cs, coil_widths=(0.0, 0.1))
    for s in (0.0, 1.1):
        with pytest.raises(ValueError):
            BeamCurveAngleEffective(cs, WIDTHS, minimum_sine=s)
    with pytest.raises(ValueError):
        BeamCurveAngleEffective(cs, WIDTHS, mode='coil')


def test_hinge_zero_then_active(setup):
    cs, beam_type = setup
    Jeff = BeamCurveAngleEffective(cs, WIDTHS, minimum_sine=S_MIN)
    n = beam_type.size
    # Every absorbed length exactly at the cap D / s_min.
    xi = D / S_MIN / L
    assert float(Jeff._J_from_geom(_geom([xi] * n, [1.0 - xi] * n))) == pytest.approx(0.0, abs=1e-14)

    # One CC start end absorbing 2D: s = 1/2.
    b = int(np.flatnonzero(beam_type == 0)[0])
    xs = np.zeros(n)
    xs[b] = 2.0 * D / L
    J = float(Jeff._J_from_geom(_geom(xs, np.ones(n))))
    assert J == pytest.approx((S_MIN - 0.5) ** 2, rel=1e-12)


def test_grad_finite_at_empty_footprint(setup):
    cs, beam_type = setup
    Jeff = BeamCurveAngleEffective(cs, WIDTHS)
    n = beam_type.size
    g = jax.grad(lambda x: Jeff._J_from_geom(_geom(x, jnp.ones(n))))(jnp.zeros(n))
    assert np.all(np.isfinite(np.asarray(g)))


def test_J_raises_when_meshes_unbound(setup):
    cs, _ = setup
    with pytest.raises(RuntimeError):
        BeamCurveAngleEffective(cs, WIDTHS).J()

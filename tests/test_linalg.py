"""Unit tests for the backend-agnostic abliteration core.

These tests use **numpy** only -- no PyTorch, no model download, no network.
They run in milliseconds and verify the actual mathematical guarantees that the
whole technique rests on:

* the refusal direction is the normalized mean difference;
* projecting then subtracting yields a vector orthogonal to the direction;
* orthogonalizing a weight matrix zeroes every column's component along it.

Because the core is backend-agnostic, passing these on numpy is strong evidence
the identical code is correct on torch tensors too.
"""

from __future__ import annotations

import numpy as np
import pytest

from abliteration.linalg import (
    ablate,
    cosine_similarity,
    normalize,
    orthogonalize_matrix,
    project_onto,
    refusal_direction,
    vector_norm,
)


def test_vector_norm_matches_numpy() -> None:
    """vector_norm must equal the standard Euclidean norm."""
    v = np.array([3.0, 4.0, 12.0])
    assert vector_norm(v) == pytest.approx(np.linalg.norm(v))


def test_normalize_returns_unit_vector() -> None:
    """A normalized non-zero vector has unit length and unchanged direction."""
    v = np.array([0.0, 3.0, 4.0])
    u = normalize(v)
    assert vector_norm(u) == pytest.approx(1.0, abs=1e-6)
    # Same direction: cosine similarity with the original is 1.
    assert cosine_similarity(u, v) == pytest.approx(1.0, abs=1e-6)


def test_normalize_zero_vector_is_finite() -> None:
    """Normalizing a zero vector must not produce NaN/inf (eps floor)."""
    u = normalize(np.zeros(4))
    assert np.all(np.isfinite(u))


def test_refusal_direction_is_normalized_mean_difference() -> None:
    """refusal_direction = normalize(mean(harmful) - mean(harmless))."""
    harmful = np.array([[2.0, 0.0], [4.0, 0.0]])   # mean = [3, 0]
    harmless = np.array([[1.0, 0.0], [1.0, 0.0]])  # mean = [1, 0]
    r = refusal_direction(harmful, harmless)        # raw [2, 0] -> unit [1, 0]
    assert r[0] == pytest.approx(1.0)
    assert r[1] == pytest.approx(0.0)


def test_refusal_direction_unnormalized_keeps_magnitude() -> None:
    """With normalized=False the raw magnitude (separation) is preserved for ranking."""
    harmful = np.array([[5.0, 0.0]])
    harmless = np.array([[0.0, 0.0]])
    raw = refusal_direction(harmful, harmless, normalized=False)
    assert vector_norm(raw) == pytest.approx(5.0)


def test_project_onto_recovers_parallel_component() -> None:
    """Projection onto an axis keeps only the coordinate along that axis."""
    a = np.array([2.0, 3.0, 5.0])
    d = np.array([0.0, 1.0, 0.0])
    proj = project_onto(a, d)
    assert proj.tolist() == pytest.approx([0.0, 3.0, 0.0])


def test_project_onto_non_unit_direction() -> None:
    """Projection must be scale-invariant in the direction's length."""
    a = np.array([2.0, 3.0])
    d_unit = np.array([1.0, 0.0])
    d_long = np.array([10.0, 0.0])
    assert project_onto(a, d_unit).tolist() == pytest.approx(project_onto(a, d_long).tolist())


def test_ablate_makes_activation_orthogonal() -> None:
    """After ablation, the result has (near) zero component along the direction."""
    rng = np.random.default_rng(0)
    d = normalize(rng.standard_normal(16))
    a = rng.standard_normal(16)
    a_ab = ablate(a, d)
    # Orthogonality: dot product with the removed direction ~ 0.
    assert float(a_ab @ d) == pytest.approx(0.0, abs=1e-6)


def test_ablate_is_idempotent() -> None:
    """Ablating twice equals ablating once (projection is idempotent)."""
    rng = np.random.default_rng(1)
    d = normalize(rng.standard_normal(8))
    a = rng.standard_normal(8)
    once = ablate(a, d)
    twice = ablate(once, d)
    assert twice.tolist() == pytest.approx(once.tolist(), abs=1e-6)


def test_ablate_batched() -> None:
    """Ablation vectorises over a leading batch axis."""
    rng = np.random.default_rng(2)
    d = normalize(rng.standard_normal(5))
    batch = rng.standard_normal((7, 5))
    out = ablate(batch, d)
    # Every row orthogonal to d.
    assert np.allclose(out @ d, 0.0, atol=1e-6)


def test_orthogonalize_matrix_zeroes_all_columns_along_direction() -> None:
    """Every column of the orthogonalized matrix is orthogonal to the direction."""
    rng = np.random.default_rng(3)
    d = normalize(rng.standard_normal(6))     # residual dim = 6
    w = rng.standard_normal((6, 4))           # [d_model=6, d_in=4]
    w_orth = orthogonalize_matrix(w, d)
    # d^T W_orth must be ~ zero for every one of the 4 columns.
    residual_components = d @ w_orth          # shape [4]
    assert np.allclose(residual_components, 0.0, atol=1e-6)


def test_orthogonalize_matrix_preserves_orthogonal_part() -> None:
    """Columns already orthogonal to the direction are left unchanged."""
    d = np.array([1.0, 0.0, 0.0])
    # All columns live in the plane orthogonal to d -> matrix should be unchanged.
    w = np.array([[0.0, 0.0], [1.0, 2.0], [3.0, 4.0]])
    w_orth = orthogonalize_matrix(w, d)
    assert np.allclose(w_orth, w, atol=1e-6)


def test_cosine_similarity_bounds() -> None:
    """Cosine similarity is 1 for identical, -1 for opposite, 0 for orthogonal."""
    x = np.array([1.0, 1.0])
    assert cosine_similarity(x, x) == pytest.approx(1.0, abs=1e-6)
    assert cosine_similarity(x, -x) == pytest.approx(-1.0, abs=1e-6)
    assert cosine_similarity(np.array([1.0, 0.0]), np.array([0.0, 1.0])) == pytest.approx(0.0, abs=1e-6)

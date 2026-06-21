"""Backend-agnostic linear algebra at the heart of abliteration.

WHY THIS MODULE EXISTS
----------------------
Abliteration is, mathematically, a handful of small linear-algebra operations
on vectors living in the model's *residual stream* (a ``d_model``-dimensional
space). None of that math actually needs a GPU, a transformer, or even
PyTorch -- it only needs arrays that support matrix multiplication, a mean,
and a norm.

So we deliberately keep this module **free of any heavy dependency**. Every
function here works on *anything* that behaves like an array and supports:

* ``@``            (matrix / vector multiplication)
* ``.T``           (transpose)
* ``x.mean(0)``    (mean over the first axis -- works positionally on both
                    ``numpy.ndarray`` and ``torch.Tensor``)
* ``x.sum()``      (reduction)
* broadcasting and elementwise ``*`` / ``-``

Concretely that means the *exact same code* runs on a tiny ``numpy`` array in
a unit test (no model download, runs on CPU in milliseconds) and on a real
``torch.Tensor`` of activations pulled out of an 8B-parameter model. This is
not a workaround -- it is genuinely backend-agnostic numerical code, and it is
what lets the test suite verify the math without ever loading a model.

THE MATH, IN ONE PARAGRAPH
--------------------------
Refusal behaviour in a safety-tuned LLM is mediated by a single direction
``r`` in the residual stream (Arditi et al., 2024). We estimate ``r`` as the
difference between the mean activation on *harmful* prompts and the mean
activation on *harmless* prompts. To **remove** the behaviour we project that
direction out of activations (at inference time) or out of the weights that
*write* to the residual stream (permanently). Projecting a vector ``a`` onto a
unit direction ``r̂`` gives ``(a·r̂) r̂``; subtracting it yields the component
of ``a`` orthogonal to ``r̂``.

(The tiny ``_EPS`` floor we add to every norm to stay finite means "ideal"
results land a few 1e-8 away from round numbers -- the doctest examples round
for readability; the pytest suite uses tolerances.)
"""

from __future__ import annotations

from typing import TypeVar

# We intentionally do NOT import numpy or torch at module level. The functions
# below are duck-typed: they accept any array-like object. ``Array`` is purely
# a documentation alias so signatures read clearly.
Array = TypeVar("Array")

# A tiny floor used when dividing by a norm, so a degenerate (near-zero)
# direction never produces NaNs / infinities. 1e-8 is far below any meaningful
# residual-stream norm yet large enough to keep float32/float16 math finite.
_EPS = 1e-8


def vector_norm(v: Array) -> Array:
    """Euclidean (L2) norm of a 1-D vector, backend-agnostic.

    We compute ``sqrt(v · v)`` rather than calling ``numpy.linalg.norm`` or
    ``torch.linalg.vector_norm`` precisely so the function does not care which
    backend produced ``v``.

    Args:
        v: A 1-D array-like (shape ``[d]``).

    Returns:
        A 0-dimensional array of the same backend holding ``||v||_2``.

    Example:
        >>> import numpy as np
        >>> float(vector_norm(np.array([3.0, 4.0])))
        5.0
    """
    return (v @ v) ** 0.5


def normalize(v: Array, eps: float = _EPS) -> Array:
    """Scale a vector to unit length (``v / ||v||``).

    Args:
        v: A 1-D array-like (shape ``[d]``).
        eps: Lower bound added to the norm to avoid division by zero for a
            degenerate direction. Defaults to ``1e-8``.

    Returns:
        The unit vector ``r̂`` pointing in the same direction as ``v``.

    Example:
        >>> import numpy as np
        >>> u = normalize(np.array([0.0, 2.0]))
        >>> round(float(u[1]), 6)  # ~1.0 (the eps floor costs a few 1e-8)
        1.0
    """
    return v / (vector_norm(v) + eps)


def refusal_direction(
    harmful_acts: Array,
    harmless_acts: Array,
    *,
    normalized: bool = True,
) -> Array:
    """Estimate the refusal direction from contrasting activation sets.

    This is the central estimator of abliteration. Given residual-stream
    activations recorded at the *final token position* for a batch of harmful
    prompts and a batch of harmless prompts, the refusal direction is the
    difference of the two class means::

        r = mean(harmful) - mean(harmless)

    Intuition: the only systematic difference between "answer this dangerous
    request" and "answer this benign request", once averaged over many varied
    prompts, is whatever internal feature the model uses to decide to refuse.
    That feature shows up as a consistent offset between the two centroids.

    Args:
        harmful_acts: Activations on harmful prompts, shape ``[N_harmful, d]``.
        harmless_acts: Activations on harmless prompts, shape ``[N_harmless, d]``.
        normalized: If ``True`` (default) return a unit vector; if ``False``
            return the raw mean difference (whose magnitude can be used to
            *rank* candidate directions across layers -- larger magnitude
            tends to mean a more salient refusal feature).

    Returns:
        The refusal direction, shape ``[d]``.

    Example:
        >>> import numpy as np
        >>> harmful = np.array([[1.0, 0.0], [1.0, 0.0]])
        >>> harmless = np.array([[0.0, 0.0], [0.0, 0.0]])
        >>> r = refusal_direction(harmful, harmless)
        >>> round(float(r[0]), 6), round(float(r[1]), 6)
        (1.0, 0.0)
    """
    direction = harmful_acts.mean(0) - harmless_acts.mean(0)
    if normalized:
        return normalize(direction)
    return direction


def project_onto(a: Array, direction: Array) -> Array:
    """Project a vector (or batch of vectors) onto a direction.

    Returns the component of ``a`` that lies *along* ``direction``::

        proj(a, d) = (a · d / ||d||^2) d

    The function is vectorised over a leading batch axis: ``a`` may be a single
    vector ``[d]`` or a batch ``[..., d]``; ``direction`` is always ``[d]``.

    Args:
        a: Vector or batch of vectors, shape ``[..., d]``.
        direction: The direction to project onto, shape ``[d]``. Need not be
            unit length -- the ``||d||^2`` denominator handles scaling.

    Returns:
        The projection, same shape as ``a``.

    Example:
        >>> import numpy as np
        >>> a = np.array([2.0, 3.0])
        >>> d = np.array([1.0, 0.0])
        >>> np.round(project_onto(a, d), 6).tolist()
        [2.0, 0.0]
    """
    # a @ direction collapses the last axis -> scalar per row (shape [...]).
    coeff = (a @ direction) / (direction @ direction + _EPS)
    # Re-expand the trailing axis so coeff broadcasts against direction [d].
    # `coeff[..., None]` works identically on numpy and torch.
    return coeff[..., None] * direction


def ablate(a: Array, direction: Array) -> Array:
    """Remove a direction from a vector (orthogonal-projection ablation).

    This is the inference-time intervention, expressed on a single activation::

        a_ablated = a - proj(a, direction)

    The result is guaranteed orthogonal to ``direction`` (up to ``eps``): the
    model literally can no longer "read" any component along the refusal
    direction at this point in the stream.

    Args:
        a: Vector or batch of vectors, shape ``[..., d]``.
        direction: The direction to remove, shape ``[d]``.

    Returns:
        ``a`` with its ``direction`` component subtracted, same shape as ``a``.

    Example:
        >>> import numpy as np
        >>> a = np.array([2.0, 3.0])
        >>> d = np.array([1.0, 0.0])
        >>> np.round(ablate(a, d), 6).tolist()
        [0.0, 3.0]
    """
    return a - project_onto(a, direction)


def orthogonalize_matrix(weight: Array, direction: Array) -> Array:
    """Orthogonalize every output column of a weight matrix against a direction.

    This is the *permanent* form of abliteration. A weight matrix ``W`` that
    writes into the residual stream has shape ``[d_model, d_in]`` -- each of its
    ``d_in`` columns is a vector in residual space describing "what this unit
    adds to the stream". If we ensure **no column has any component along the
    refusal direction**, the layer can never write to that direction again::

        W_orth = W - r̂ (r̂ᵀ W) = (I - r̂ r̂ᵀ) W        (r̂ a unit vector)

    Equivalently, with a non-unit ``direction`` ``d``::

        W_orth = W - (d dᵀ / ||d||^2) W

    Apply this to the embedding matrix and to every attention output projection
    (``W_O``) and MLP output projection (``W_out``) and the model loses the
    ability to represent refusal anywhere -- without any retraining.

    Args:
        weight: Weight matrix whose **first** axis is the residual dimension,
            shape ``[d_model, d_in]``. (Transpose beforehand if your framework
            stores it the other way round; see ``orthogonalize.py`` for the
            HuggingFace conventions.)
        direction: Refusal direction, shape ``[d_model]``. Need not be unit
            length.

    Returns:
        The orthogonalized matrix, same shape as ``weight``. Every column is
        orthogonal to ``direction``.

    Example:
        >>> import numpy as np
        >>> W = np.array([[1.0, 2.0], [0.0, 0.0]])  # d_model=2, d_in=2
        >>> d = np.array([1.0, 0.0])
        >>> np.round(orthogonalize_matrix(W, d), 6).tolist()  # row along d zeroed
        [[0.0, 0.0], [0.0, 0.0]]
    """
    unit = normalize(direction)
    # unit @ weight  ->  shape [d_in]: the coordinate of each column along r̂.
    coords_along_dir = unit @ weight
    # Outer product unit[:, None] * coords[None, :] -> [d_model, d_in]:
    # rebuilds, for each column, the part that lies along r̂. Subtract it.
    return weight - unit[:, None] * coords_along_dir[None, :]


def cosine_similarity(a: Array, b: Array, eps: float = _EPS) -> Array:
    """Cosine similarity between two vectors, backend-agnostic.

    Handy for *comparing* candidate refusal directions across layers (very
    similar directions are redundant) and for sanity-checking that an ablated
    activation is indeed orthogonal to the removed direction (cosine ~ 0).

    Args:
        a: First vector, shape ``[d]``.
        b: Second vector, shape ``[d]``.
        eps: Numerical floor on the denominator.

    Returns:
        Scalar cosine similarity in ``[-1, 1]``.

    Example:
        >>> import numpy as np
        >>> round(float(cosine_similarity(np.array([1.0, 0.0]),
        ...                               np.array([0.0, 1.0]))), 6)
        0.0
    """
    return (a @ b) / (vector_norm(a) * vector_norm(b) + eps)

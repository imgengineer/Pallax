"""Runtime compatibility shims across supported JAX / Flax releases.

Keep top-level imports zero-cost (no eager ``import jax``) so ``import pallax``
preserves PEP 562 lazy loading.
"""

from __future__ import annotations


def ensure_flax_jax_compat() -> None:
    """Restore ``jax._src.tree_util._registry`` for ``flax<=0.12.12`` on ``jax>=0.12.2``.

    ``jax==0.12.2`` removed the private ``jax._src.tree_util._registry`` dict in
    favor of ``jax.tree_util.is_tree_node`` (adopted by upstream Flax PR #5640,
    unreleased on PyPI as of ``flax==0.12.12``). Flax only queries membership
    (``cls in JAX_PYTREE_REGISTRY``), so a minimal ``__contains__`` shim keeps
    PyPI ``flax==0.12.12`` working cleanly under ``jax>=0.12.2`` while remaining
    a no-op on ``jax<0.12.2`` and future ``flax>=0.12.13``.
    """
    import jax
    from jax._src import tree_util as _jtu

    if not hasattr(_jtu, "_registry") and hasattr(jax.tree_util, "is_tree_node"):

        class _JaxPytreeRegistryShim:
            def __contains__(self, tp: object) -> bool:
                return bool(jax.tree_util.is_tree_node(tp))

        _jtu._registry = _JaxPytreeRegistryShim()

"""Pytest bootstrap ensuring Flax<=0.12.12 imports cleanly under JAX>=0.12.2."""

from __future__ import annotations

from pallax._jax_compat import ensure_flax_jax_compat

ensure_flax_jax_compat()

"""Shared pytest configuration.

JAX defaults to 32-bit floats; the reference cross-checks need double
precision to agree with the Rust kernel at tight tolerances.
"""

import jax

jax.config.update("jax_enable_x64", True)

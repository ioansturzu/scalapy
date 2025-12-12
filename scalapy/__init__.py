"""Scalapy package.

========================
scalapy (:mod:`scalapy`)
========================

.. currentmodule:: scalapy

Scalapy is a python package for performing distributed linear algebra using ScaLAPACK.
"""

from .core import *  # noqa: F401,F403
from .routines import *  # noqa: F401,F403

from . import (
  core,
  routines,
  misc,
  blacs,
  dmd_base,
  dmd_utils,
)

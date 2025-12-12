"""
================================================
scalapy Utilities (:mod:`~pyscalapack.util`)
================================================


Routines
========

.. autosummary::
    :toctree: generated/

    flatten
"""

from typing import Any, Iterable, TypeAlias

import numpy as np

from . import core

DTypeLike: TypeAlias = np.dtype[Any] | type[np.generic]


def flatten(x: Iterable[Any]) -> list[Any]:
  """
  Flatten nested lists and tuples into a single list.

  Parameters
  ----------
  x:
    Iterable of elements, possibly containing nested lists or tuples.

  Returns
  -------
  list[Any]
    New list containing all nested elements in left-to-right order.
  """
  result: list[Any] = []
  for element in x:
    if isinstance(element, (list, tuple)):
      result.extend(flatten(element))
    else:
      result.append(element)
  return result


def assert_square(A: Any) -> None:
  """
  Validate that a matrix or collection of matrices is square.

  Parameters
  ----------
  A:
    Matrix-like object or nested combination of matrix-like objects with a
    ``shape`` attribute.
  """
  for matrix in flatten([A]):
    rows, cols = matrix.shape
    if rows != cols:
      raise core.ScalapyException(
        "Matrix must be square (has dimensions %i x %i)." % (rows, cols)
      )


def real_equiv(dtype: DTypeLike) -> type[np.floating]:
  """
  Return the real dtype with the same precision as the given dtype.

  Parameters
  ----------
  dtype:
    Numpy floating or complex dtype or scalar type.

  Returns
  -------
  type[numpy.floating]
    The real scalar type with matching precision.

  Raises
  ------
  ScalapyException
    If the dtype is not supported.
  """
  if dtype == np.float32 or dtype == np.complex64:
    return np.float32

  if dtype == np.float64 or dtype == np.complex128:
    return np.float64

  raise core.ScalapyException("Unsupported data type.")


def complex_equiv(dtype: DTypeLike) -> type[np.complexfloating]:
  """
  Return the complex dtype with the same precision as the given dtype.

  Parameters
  ----------
  dtype:
    Numpy floating or complex dtype or scalar type.

  Returns
  -------
  type[numpy.complexfloating]
    The complex scalar type with matching precision.

  Raises
  ------
  ScalapyException
    If the dtype is not supported.
  """
  if dtype == np.float32 or dtype == np.complex64:
    return np.complex64

  if dtype == np.float64 or dtype == np.complex128:
    return np.complex128

  raise core.ScalapyException("Unsupported data type.")

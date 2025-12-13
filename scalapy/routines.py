"""
High-level interface to ScaLAPACK.

This module presents a high-level interface to ScaLAPACK modeled on the API
of ``scipy.linalg``. The set of routines is focused on commonly used decompositions
and linear algebra operations.

Routines
========

.. autosummary::
    :toctree: generated/

    _pxxxevr
    _pxxxgvx
    eigh
    cholesky
    dot
    lu
    svd
    inv
    triinv
    pinv
    pinv2
    qr
    transpose
    conj
    hconj
    copy
    copy_sliced
    extract_vector
    resort
    triu
    tril
"""

from __future__ import annotations

import logging
import sys
from functools import partial
from typing import TYPE_CHECKING, Any, Dict, Iterable, Optional, Sequence, Tuple, Union
from warnings import warn

import numpy as np

from . import core, util
from . import lowlevel as ll
from .blockcyclic import numrc

if TYPE_CHECKING:
  from .core import DistributedMatrix

logger = logging.getLogger(__name__)


def _pxxxevr(
  jobz: str,
  erange: str,
  uplo: str,
  A: DistributedMatrix,
  vl: float,
  vu: float,
  il: int,
  iu: int,
) -> Tuple[np.ndarray, DistributedMatrix, int, int, int]:
  """Wrapper for ScaLAPACK p?syevr (symmetric/hermitian eigenproblem)."""
  n = A.shape[0]

  w = np.empty(n, dtype=util.real_equiv(A.dtype))
  Z = core.empty_like(A)

  args = [jobz, erange, uplo, n, A, vl, vu, il, iu, w, Z]

  call_table: Dict[str, Tuple[Any, list[Any]]] = {
    "S": (ll.pssyevr, args + [ll.WorkArray("S", "I")]),
    "D": (ll.pdsyevr, args + [ll.WorkArray("D", "I")]),
    "C": (ll.pcheevr, args + [ll.WorkArray("C", "S", "I")]),
    "Z": (ll.pzheevr, args + [ll.WorkArray("Z", "D", "I")]),
  }

  func, call_args = call_table[A.sc_dtype]
  m, nz, info = func(*call_args)

  return w, Z, m, nz, info


def _pxxxgvx(
  ibtype: int,
  jobz: str,
  erange: str,
  uplo: str,
  A: DistributedMatrix,
  B: DistributedMatrix,
  vl: float,
  vu: float,
  il: int,
  iu: int,
  abstol: float = 0.0,
  orfac: float = -1.0,
) -> Tuple[np.ndarray, DistributedMatrix, int, int, int, np.ndarray, np.ndarray, np.ndarray]:
  """Wrapper for ScaLAPACK p?sygvx/p?hegvx (generalized symmetric/hermitian eigenproblem)."""
  n = A.shape[0]

  # The ScaLAPACK documentation recommends setting ``abstol`` to a small
  # positive value such as ``2*LAMCH('S')`` to request high relative
  # accuracy.  Passing zero leaves the choice to the underlying library and
  # has been observed to occasionally return eigenvectors that fall outside
  # the expected error tolerance for our randomized test matrices.  Using
  # the dtype-specific machine epsilon provides a predictable, tight
  # tolerance without requiring any extra inputs from callers.
  if abstol == 0.0:
    abstol = np.finfo(util.real_equiv(A.dtype)).eps

  w = np.zeros(n, dtype=util.real_equiv(A.dtype))
  Z = core.empty_like(A)

  # First part of arguments
  args1 = [
    ibtype,
    jobz,
    erange,
    uplo,
    n,
    A,
    B,
    vl,
    vu,
    il,
    iu,
    abstol,
    w,
    orfac,
    Z,
  ]

  # Second part: expert-mode arguments
  npmul = np.prod(A.context.shape)  # NPROW * NPCOL
  ifail = np.zeros(n, dtype=np.int32)
  iclustr = np.zeros(2 * npmul, dtype=np.int32)
  gap = np.zeros(npmul, dtype=util.real_equiv(A.dtype))

  args2 = [ifail, iclustr, gap]

  call_table: Dict[str, Tuple[Any, list[Any]]] = {
    "S": (ll.pssygvx, args1 + [ll.WorkArray("S", "I")] + args2),
    "D": (ll.pdsygvx, args1 + [ll.WorkArray("D", "I")] + args2),
    "C": (ll.pchegvx, args1 + [ll.WorkArray("C", "S", "I")] + args2),
    "Z": (ll.pzhegvx, args1 + [ll.WorkArray("Z", "D", "I")] + args2),
  }

  func, call_args = call_table[A.sc_dtype]
  m, nz, info = func(*call_args)

  return w, Z, m, nz, info, ifail, iclustr, gap


def _pxlapv2(
  direc: str,
  rowcol: str,
  A: DistributedMatrix,
  ipiv: DistributedMatrix,
) -> None:
  """Wrapper for ScaLAPACK p?lapv2 (local pivoting)."""
  m, n = A.shape
  args = [direc, rowcol, m, n, A, ipiv]

  call_table: Dict[str, Tuple[Any, list[Any]]] = {
    "S": (ll.pslapv2, args),
    "D": (ll.pdlapv2, args),
    "C": (ll.pclapv2, args),
    "Z": (ll.pzlapv2, args),
  }

  func, call_args = call_table[A.sc_dtype]
  func(*call_args)


def _pxlapiv(
  direc: str,
  rowcol: str,
  pivroc: str,
  A: DistributedMatrix,
  ipiv: DistributedMatrix,
) -> None:
  """Wrapper for ScaLAPACK p?lapiv (distributed pivoting)."""
  m, n = A.shape
  ip = int(rowcol == "C")
  jp = int(rowcol == "C")
  descip = np.zeros(9)
  iwork = np.zeros((m, n), dtype=np.int32)

  args = [direc, rowcol, pivroc, m, n, A, ipiv, ip, jp, descip, iwork]

  call_table: Dict[str, Tuple[Any, list[Any]]] = {
    "S": (ll.pslapiv, args),
    "D": (ll.pdlapiv, args),
    "C": (ll.pclapiv, args),
    "Z": (ll.pzlapiv, args),
  }

  func, call_args = call_table[A.sc_dtype]
  func(*call_args)


def eigh(
  A: DistributedMatrix,
  B: Optional[DistributedMatrix] = None,
  *,
  lower: bool = True,
  eigvals_only: bool = False,
  overwrite_a: bool = False,
  overwrite_b: bool = False,
  type_: int = 1,
  eigbounds: Optional[Tuple[float, float]] = None,
  eigvals: Optional[Tuple[int, int]] = None,
) -> Union[np.ndarray, Tuple[np.ndarray, DistributedMatrix]]:
  """Solve a symmetric/hermitian eigenvalue problem.

  Parameters
  ----------
  A
    A complex Hermitian or real symmetric matrix.
  B
    A complex Hermitian or real symmetric positive definite matrix for the
    generalized problem, or None for the standard problem.
  lower
    If True, use the lower triangle of the input matrices; otherwise use
    the upper triangle.
  eigvals_only
    If True, compute only eigenvalues; otherwise compute eigenvalues and
    eigenvectors.
  overwrite_a, overwrite_b
    If True, the corresponding input may be overwritten; if False, a copy
    is used.
  type_
    Problem type for the generalized problem (1, 2, or 3).
  eigbounds
    Pair (vl, vu) specifying an interval of eigenvalues.
  eigvals
    Pair of inclusive indices (lo, hi) specifying eigenvalues by index.

  Returns
  -------
  evals or (evals, evecs)
    Eigenvalues as a 1D numpy array, and optionally eigenvectors as a
    distributed matrix.
  """
  util.assert_square(A)

  task = "N" if eigvals_only else "V"
  erange = "A"
  uplo = "L" if lower else "U"
  n = A.shape[0]
  vl, vu = 0.0, 1.0
  il, iu = 1, 1

  if eigbounds is not None:
    vl, vu = eigbounds
    if vl > vu:
      raise AssertionError(f"Invalid range [{vl}, {vu}]")
    erange = "V"
  elif eigvals is not None:
    il = eigvals[0] + n + 1 if eigvals[0] < 0 else eigvals[0] + 1
    iu = eigvals[1] + n + 1 if eigvals[1] < 0 else eigvals[1] + 1
    if not (1 <= il <= iu <= n):
      raise AssertionError(f"Invalid indices {il}, {iu}")
    erange = "I"

  A_work = A if overwrite_a else A.copy()

  if B is None:
    evals, evecs, m, nz, info = _pxxxevr(task, erange, uplo, A_work, vl, vu, il, iu)

    if info == 0:
      if task == "N":
        return evals[:m]
      return evals[:m], evecs[:, :m]

    if info < 0:
      raise core.ScalapackException(f"Failure with info = {info}")
    raise core.ScalapackException("Unknown error")

  util.assert_square(B)
  A.assert_same_distribution(B)
  if A.shape != B.shape:
    raise AssertionError("Not the same global shape")

  B_work = B if overwrite_b else B.copy()

  if type_ not in (1, 2, 3):
    raise core.ScalapackException("Type argument invalid.")

  # Use dtype-aware tolerances to encourage better eigenvector orthogonality.
  dtype_eps = np.finfo(util.real_equiv(A_work.dtype)).eps
  abstol = dtype_eps
  orfac = np.sqrt(dtype_eps)

  evals, evecs, m, nz, info, ifail, fail_cluster_ix, fail_gap_size = _pxxxgvx(
    type_,
    task,
    erange,
    uplo,
    A_work,
    B_work,
    vl,
    vu,
    il,
    iu,
    abstol=abstol,
    orfac=orfac,
  )

  if info < 0:
    raise core.ScalapackException(f"Failure with info = {info}")
  if info > 0:
    if info % 2 != 0:
      raise core.ScalapackException("One or more eigenvectors failed to converge")
    if (info // 2) % 2 != 0:
      cluster_info = ", ".join(
        f"[vecs {fr - 1}-{to - 1} gap {gap:.3e} "
        f"(reported) / "
        f"{(evals[fr:to] - evals[fr - 1:to - 1]).min():.3e} (returned)]"
        for fr, to, gap in zip(
          fail_cluster_ix[::2],
          fail_cluster_ix[1::2],
          fail_gap_size,
        )
        if fr != 0
      )
      warn(
        "Eigenvectors corresponding to eigenvalue cluster(s) "
        f"{cluster_info} could not be re-orthogonalized because of "
        "insufficient workspace"
      )
    elif (info // 4) % 2 != 0:
      raise core.ScalapackException(
        "Space limit prevented p?sygvx from computing all of the "
        f"eigenvectors between {vl} and {vu}. The number of eigenvectors "
        f"computed is {nz}"
      )
    elif (info // 8) % 2 != 0:
      raise core.ScalapackException("p?stebz failed to compute eigenvalues")
    elif (info // 16) % 2 != 0:
      raise core.ScalapackException(
        "The smallest minor order %d of `B` is not positive definite"
        % ifail[0]
      )
    else:
      raise core.ScalapackException("Unknown error")

  if task == "N":
    return evals[:m]
  return evals[:m], evecs[:, :m]


def cholesky(
  A: DistributedMatrix,
  *,
  lower: bool = False,
  overwrite_a: bool = False,
  zero_triangle: bool = True,
) -> DistributedMatrix:
  """Compute the Cholesky factorization of a symmetric/hermitian matrix.

  Parameters
  ----------
  A
    Matrix to factorize.
  lower
    If True, compute the lower Cholesky factor; otherwise compute the upper.
  overwrite_a
    If True, the factorization may overwrite ``A``; otherwise a copy is used.
  zero_triangle
    If True, explicitly zero the unused triangle after factorization.

  Returns
  -------
  DistributedMatrix
    The Cholesky factor as a distributed matrix.
  """
  util.assert_square(A)

  A_work = A if overwrite_a else A.copy()
  uplo = "L" if lower else "U"
  n = A_work.shape[0]

  args = [uplo, n, A_work]

  call_table: Dict[str, Tuple[Any, list[Any]]] = {
    "S": (ll.pspotrf, args),
    "D": (ll.pdpotrf, args),
    "C": (ll.pcpotrf, args),
    "Z": (ll.pzpotrf, args),
  }

  func, call_args = call_table[A_work.sc_dtype]
  info = func(*call_args)

  if info < 0:
    raise core.ScalapackException("Failure.")
  if info > 0:
    raise core.ScalapackException(
      "The leading minor of order %d is not positive-definite, "
      "and the factorization could not be completed." % info
    )

  if zero_triangle:
    ri, ci = A_work.indices()
    mask = (ci <= ri) if lower else (ci >= ri)
    A_work.local_array[:] = A_work.local_array * mask

  return A_work


def dot(
  A: Union[DistributedMatrix, np.ndarray],
  B: Union[DistributedMatrix, np.ndarray],
  transA: str = "N",
  transB: str = "N",
) -> DistributedMatrix:
  """Distributed matrix multiplication and matrix-vector products.

  Parameters
  ----------
  A, B
    Either distributed matrices or one distributed matrix and a 1D numpy
    array representing a vector.
  transA, transB
    Options for transposing or conjugating the inputs:
    'N' for none, 'T' for transpose, 'C' for Hermitian transpose.

  Returns
  -------
  DistributedMatrix
    Result of the multiplication in distributed form.
  """
  dmA = isinstance(A, core.DistributedMatrix)
  dmB = isinstance(B, core.DistributedMatrix)
  npA = isinstance(A, np.ndarray) and A.ndim == 1
  npB = isinstance(B, np.ndarray) and B.ndim == 1

  if dmA and dmB:
    return core.dot_mat_mat(A, B, trans_a=transA, trans_b=transB)

  if npA and dmB:
    return core.dot_mat_vec(A, B, left=True, trans_b=transB)

  if dmA and npB:
    if transA == "N":
      return core.dot_mat_vec(A, B, left=False)
    if transA == "T":
      return core.dot_mat_vec(transpose(A), B, left=False)
    if transA == "C":
      return core.dot_mat_vec(hconj(A), B, left=False)

  logger.error(
    "Unexpected input for function %s: A=%r, B=%r",
    dot.__name__,
    type(A),
    type(B),
  )
  sys.exit(1)


def lu(
  A: DistributedMatrix,
  overwrite_a: bool = False,
) -> Tuple[DistributedMatrix, np.ndarray]:
  """Compute the LU factorization of a general m-by-n distributed matrix.

  The factorization has the form::

      A = P * L * U

  where ``P`` is a permutation matrix, ``L`` is lower-triangular with unit
  diagonal elements (lower trapezoidal if m > n) and ``U`` is upper-triangular
  (upper trapezoidal if m < n).

  Parameters
  ----------
  A
    Matrix to factorize.
  overwrite_a
    If True, the factorization may overwrite ``A``; otherwise a copy is used.

  Returns
  -------
  (lu, ipiv)
    The LU-factored matrix as a distributed matrix and the pivot array.
  """
  A_work = A if overwrite_a else A.copy()
  m, n = A_work.shape

  ipiv = np.zeros((A_work.local_shape[0] + A_work.block_shape[0]), dtype="i")
  args = [m, n, A_work, ipiv]

  call_table: Dict[str, Tuple[Any, list[Any]]] = {
    "S": (ll.psgetrf, args),
    "D": (ll.pdgetrf, args),
    "C": (ll.pcgetrf, args),
    "Z": (ll.pzgetrf, args),
  }

  func, call_args = call_table[A_work.sc_dtype]
  info = func(*call_args)

  if info < 0:
    raise core.ScalapackException("Failure.")

  return A_work, ipiv


def svd(
  A: DistributedMatrix,
  overwrite_a: bool = True,
  compute_u: bool = True,
  compute_v: bool = True,
) -> Union[
  Tuple[DistributedMatrix, np.ndarray, DistributedMatrix],
  Tuple[DistributedMatrix, np.ndarray],
  Tuple[np.ndarray, DistributedMatrix],
  np.ndarray,
]:
  """Compute the singular value decomposition of a distributed matrix.

  Factors ``A`` as ``U * diag(s) * VT``, where ``U`` and ``VT`` are unitary
  and ``s`` is a vector of singular values.

  Parameters
  ----------
  A
    Matrix to factorize, of shape (m, n).
  overwrite_a
    If True, the factorization may overwrite ``A``; otherwise a copy is used.
  compute_u, compute_v
    If True, compute the corresponding singular vectors.

  Returns
  -------
  (U, s, VT), (U, s), (s, VT), or s
    Depending on ``compute_u`` and ``compute_v``.
  """
  A_work = A if overwrite_a else A.copy()

  m, n = A_work.shape
  size = min(m, n)
  sizeb = max(m, n)

  U = core.empty_like(A_work, shape=[m, size])
  VT = core.empty_like(A_work, shape=[size, n])
  s = np.empty(size, dtype=util.real_equiv(A_work.dtype))

  jobu = "V" if compute_u else "N"
  jobvt = "V" if compute_v else "N"
  args = [jobu, jobvt, m, n, A_work, s, U, VT]

  call_table: Dict[str, Tuple[Any, list[Any]]] = {
    "S": (ll.psgesvd, args + [ll.WorkArray("S")]),
    "D": (ll.pdgesvd, args + [ll.WorkArray("D")]),
    "C": (
      ll.pcgesvd,
      args + [ll.WorkArray("C")] + [np.zeros(1 + 4 * sizeb, dtype=np.float32)],
    ),
    "Z": (
      ll.pzgesvd,
      args + [ll.WorkArray("Z")] + [np.zeros(1 + 4 * sizeb, dtype=np.float64)],
    ),
  }

  func, call_args = call_table[A_work.sc_dtype]
  info = func(*call_args)

  if info < 0:
    raise core.ScalapackException("Failure.")

  if compute_u:
    if compute_v:
      return U, s, VT
    return U, s

  if compute_v:
    return s, VT
  return s


def inv(
  A: DistributedMatrix,
  overwrite_a: bool = False,
) -> DistributedMatrix:
  """Compute the inverse of a general square distributed matrix.

  The inverse is computed via an LU factorization followed by inversion of
  the LU-factored matrix.

  Parameters
  ----------
  A
    Matrix to invert (must be square).
  overwrite_a
    If True, the inversion may overwrite ``A``; otherwise a copy is used.

  Returns
  -------
  DistributedMatrix
    The inverse of ``A``.
  """
  util.assert_square(A)

  A_work = A if overwrite_a else A.copy()
  n, _ = A_work.shape

  ipiv = np.zeros((A_work.local_shape[0] + A_work.block_shape[0]), dtype="i")
  args_lu = [n, n, A_work, ipiv]

  call_table_lu: Dict[str, Tuple[Any, list[Any]]] = {
    "S": (ll.psgetrf, args_lu),
    "D": (ll.pdgetrf, args_lu),
    "C": (ll.pcgetrf, args_lu),
    "Z": (ll.pzgetrf, args_lu),
  }

  func_lu, call_args_lu = call_table_lu[A_work.sc_dtype]
  info = func_lu(*call_args_lu)
  if info < 0:
    raise core.ScalapackException("Failure.")

  args_inv = [n, A_work, ipiv]
  call_table_inv: Dict[str, Tuple[Any, list[Any]]] = {
    "S": (ll.psgetri, args_inv + [ll.WorkArray("S", "I")]),
    "D": (ll.pdgetri, args_inv + [ll.WorkArray("D", "I")]),
    "C": (ll.pcgetri, args_inv + [ll.WorkArray("C", "I")]),
    "Z": (ll.pzgetri, args_inv + [ll.WorkArray("Z", "I")]),
  }

  func_inv, call_args_inv = call_table_inv[A_work.sc_dtype]
  info = func_inv(*call_args_inv)
  if info < 0:
    raise core.ScalapackException("Failure.")

  return A_work


def triinv(
  A: DistributedMatrix,
  *,
  lower: bool = False,
  unit_triangular: bool = False,
  overwrite_a: bool = True,
) -> DistributedMatrix:
  """Compute the inverse of a triangular distributed matrix.

  Parameters
  ----------
  A
    Upper or lower triangular matrix to invert.
  lower
    If True, ``A`` is treated as lower triangular; otherwise upper.
  unit_triangular
    If True, the diagonal of ``A`` is assumed to be unity.
  overwrite_a
    If True, the inversion may overwrite ``A``; otherwise a copy is used.

  Returns
  -------
  DistributedMatrix
    The inverse of ``A``.
  """
  util.assert_square(A)

  A_work = A if overwrite_a else A.copy()
  n, _ = A_work.shape

  uplo = "L" if lower else "U"
  diag = "U" if unit_triangular else "N"

  args = [uplo, diag, n, A_work]

  call_table: Dict[str, Tuple[Any, list[Any]]] = {
    "S": (ll.pstrtri, args),
    "D": (ll.pdtrtri, args),
    "C": (ll.pctrtri, args),
    "Z": (ll.pztrtri, args),
  }

  func, call_args = call_table[A_work.sc_dtype]
  info = func(*call_args)

  if info < 0:
    raise core.ScalapackException("Failure.")
  if info > 0:
    raise core.ScalapackException(
      "The triangular matrix is singular and its inverse can not be computed."
    )

  return A_work


def pinv(
  A: DistributedMatrix,
  overwrite_a: bool = False,
) -> DistributedMatrix:
  """Compute the Moore–Penrose pseudo-inverse using a least-squares solver.

  Parameters
  ----------
  A
    Matrix to pseudo-invert, of shape (m, n).
  overwrite_a
    If True, the least-squares solve may overwrite ``A``; otherwise a copy
    is used.

  Returns
  -------
  DistributedMatrix
    Matrix containing the pseudo-inverse in its first ``n`` rows, for a
    distributed matrix of global shape (max(m, n), m).
  """
  # util.assert_square(A)  # intentionally not enforced

  A_work = A if overwrite_a else A.copy()
  m, n = A_work.shape

  B = core.eye_like(A_work, shape=[max(m, n), m])

  args = ["N", m, n, m, A_work, B]

  call_table: Dict[str, Tuple[Any, list[Any]]] = {
    "S": (ll.psgels, args + [ll.WorkArray("S")]),
    "D": (ll.pdgels, args + [ll.WorkArray("D")]),
    "C": (ll.pcgels, args + [ll.WorkArray("C")]),
    "Z": (ll.pzgels, args + [ll.WorkArray("Z")]),
  }

  func, call_args = call_table[A_work.sc_dtype]
  info = func(*call_args)

  if info < 0:
    raise core.ScalapackException("Failure.")

  return B


def pinv2(
  A: DistributedMatrix,
  overwrite_a: bool = False,
  cond: Optional[float] = None,
  rcond: Optional[float] = None,
  return_rank: bool = False,
  check_finite: bool = True,  # noqa: ARG002
) -> Union[DistributedMatrix, Tuple[DistributedMatrix, int]]:
  """Compute the Moore–Penrose pseudo-inverse using the SVD.

  Parameters
  ----------
  A
    Matrix to pseudo-invert.
  overwrite_a
    If True, the SVD may overwrite ``A``; otherwise a copy is used.
  cond, rcond
    Cutoff for small singular values; ``rcond`` takes precedence over
    ``cond`` if given. Singular values smaller than
    ``rcond * largest_singular_value`` are treated as zero. If None or -1,
    a machine-precision-based default is used.
  return_rank
    If True, also return the effective numerical rank.
  check_finite
    Placeholder parameter for API compatibility.

  Returns
  -------
  DistributedMatrix or (DistributedMatrix, int)
    The pseudo-inverse, and optionally the effective rank.
  """
  A_work = A if overwrite_a else A.copy()

  U, s, VH = svd(A_work, overwrite_a=True)

  if rcond is not None:
    cond = rcond
  if cond in (None, -1):
    t = s.dtype.char.lower()
    factor = {"f": 1e3, "d": 1e6}
    cond = factor[t] * np.finfo(t).eps

  rank = int(np.sum(s > cond * np.max(s)))
  if rank == 0:
    B_zero = core.zeros_like(A)
    if return_rank:
      return B_zero, 0
    return B_zero

  psigma_diag = 1.0 / s[:rank]

  B = dot(U[:, :rank] * psigma_diag[None, :], VH[:rank]).H

  if return_rank:
    return B, rank
  return B


def qr(
  a: DistributedMatrix,
  overwrite_a: bool = False,
  mode: str = "reduced",
) -> Tuple[DistributedMatrix, DistributedMatrix]:
  """Compute the QR factorization of a distributed matrix.

  Currently only the "reduced" mode is supported.

  Parameters
  ----------
  a
    Real or complex-valued matrix to decompose.
  overwrite_a
    If True, the factorization may overwrite ``a``; otherwise a copy is used.
  mode
    Factorization mode; only "reduced" is supported.

  Returns
  -------
  (q, r)
    Q and R factors as distributed matrices.
  """
  if mode != "reduced":
    raise AssertionError("Only 'reduced' mode is supported.")

  a_work = a if overwrite_a else a.copy()
  m, n = a_work.shape
  rank = min(m, n)

  tau = np.zeros(
    numrc(rank, a_work.block_shape[1], a_work.context.pos[1], a_work.context.shape[1]),
    dtype=a_work.dtype,
  )

  args_qrf = [m, n, a_work, tau]
  call_table_qrf: Dict[str, Tuple[Any, list[Any]]] = {
    "S": (ll.psgeqrf, args_qrf + [ll.WorkArray("S")]),
    "D": (ll.pdgeqrf, args_qrf + [ll.WorkArray("D")]),
    "C": (ll.pcgeqrf, args_qrf + [ll.WorkArray("C")]),
    "Z": (ll.pzgeqrf, args_qrf + [ll.WorkArray("Z")]),
  }
  func_qrf, call_args_qrf = call_table_qrf[a_work.sc_dtype]
  info = func_qrf(*call_args_qrf)
  if info < 0:
    raise core.ScalapackException(f"scalapack qrf reports error {info}")

  if m > n:
    r = triu(a_work[:n])
  else:
    r = triu(a_work)

  args_gqr = [m, rank, rank, a_work, tau]
  call_table_gqr: Dict[str, Tuple[Any, list[Any]]] = {
    "S": (ll.psorgqr, args_gqr + [ll.WorkArray("S")]),
    "D": (ll.pdorgqr, args_gqr + [ll.WorkArray("D")]),
    "C": (ll.pcungqr, args_gqr + [ll.WorkArray("C")]),
    "Z": (ll.pzungqr, args_gqr + [ll.WorkArray("Z")]),
  }

  func_gqr, call_args_gqr = call_table_gqr[a_work.sc_dtype]
  info = func_gqr(*call_args_gqr)
  if info < 0:
    raise core.ScalapackException(f"scalapack gqr reports error {info}")

  if m < n:
    q = a_work[:, :m]
  else:
    q = a_work

  return q, r


def transpose(A: DistributedMatrix) -> DistributedMatrix:
  """Return the transpose of a distributed matrix."""
  return A.transpose()


def conj(A: DistributedMatrix) -> DistributedMatrix:
  """Return the complex conjugate of a distributed matrix."""
  return A.conj()


def hconj(A: DistributedMatrix) -> DistributedMatrix:
  """Return the Hermitian conjugate (conjugate transpose) of a distributed matrix."""
  return A.hconj()


def copy(
  a: DistributedMatrix,
  which: Optional[str] = None,
  out: Optional[DistributedMatrix] = None,
  slice1: Optional[slice] = None,
  slice2: Optional[slice] = None,
) -> DistributedMatrix:
  """Copy a distributed matrix, optionally restricted to a triangular part or slice.

  Parameters
  ----------
  a
    Matrix to copy.
  which
    Region to copy: 'U' (upper), 'L' (lower), or None for all.
  out
    Optional output matrix; if None, a new zero-like matrix is allocated.
  slice1, slice2
    Optional slices along axis 0 and 1.

  Returns
  -------
  DistributedMatrix
    The copied matrix.
  """
  if out is None:
    out = core.zeros_like(a)
  if a.shape != out.shape:
    raise AssertionError(f"out shape mismatch: {out.shape} vs {a.shape} (expected)")

  if slice1 is None:
    slice1 = slice(None)

  if slice2 is None:
    slice2 = slice(None)

  if which is None:
    which = "A"

  sub_a = a[slice1, slice2]
  m, n = sub_a.shape
  args = [which, m, n, sub_a, out]
  sc_dtype = sub_a.sc_dtype

  call_table: Dict[str, Tuple[Any, list[Any]]] = {
    "S": (ll.pslacpy, args),
    "D": (ll.pdlacpy, args),
    "C": (ll.pclacpy, args),
    "Z": (ll.pzlacpy, args),
  }

  func, call_args = call_table[sc_dtype]
  func(*call_args)
  return out


def copy_sliced(
  a: DistributedMatrix,
  out: Optional[DistributedMatrix] = None,
  slice1: Optional[slice] = None,
  slice2: Optional[slice] = None,
) -> DistributedMatrix:
  """Copy a slice of a distributed matrix into another distributed matrix.

  Parameters
  ----------
  a
    Matrix to slice and copy.
  out
    Optional output matrix; if None, a new zero-like matrix is allocated.
  slice1, slice2
    Optional slices along axis 0 and 1.

  Returns
  -------
  DistributedMatrix
    The resulting copy.
  """
  if out is None:
    out = core.zeros_like(a)
  if a.shape != out.shape:
    raise AssertionError(f"out shape mismatch: {out.shape} vs {a.shape} (expected)")

  if slice1 is None:
    slice1 = slice(None)

  if slice2 is None:
    slice2 = slice(None)

  sub_a = a[slice1, slice2]
  m, n = sub_a.shape
  args = ["A", m, n, sub_a, out]
  sc_dtype = sub_a.sc_dtype

  call_table: Dict[str, Tuple[Any, list[Any]]] = {
    "S": (ll.pslacpy, args),
    "D": (ll.pdlacpy, args),
    "C": (ll.pclacpy, args),
    "Z": (ll.pzlacpy, args),
  }

  func, call_args = call_table[sc_dtype]
  func(*call_args)
  return out


def extract_vector(
  a: DistributedMatrix,
  rowcol: bool = False,
  idx: int = 0,
) -> np.ndarray:
  """Extract a row or column as a numpy vector from a distributed matrix.

  Parameters
  ----------
  a
    Matrix from which to extract.
  rowcol
    If False, extract a column; if True, extract a row.
  idx
    Index of the row or column.

  Returns
  -------
  np.ndarray
    The extracted vector as a dense array.
  """
  if not rowcol:
    return a[:, idx].numpy()
  return a[idx, :].numpy()


def resort(
  a: DistributedMatrix,
  indices: Union[Sequence[int], np.ndarray],
  out: Optional[DistributedMatrix] = None,
  axis: Optional[int] = None,
) -> DistributedMatrix:
  """Resort entries of a distributed matrix along a given axis.

  Parameters
  ----------
  a
    Matrix to reorder.
  indices
    Permutation indices describing the new order (0-based).
  out
    Optional output matrix; if None, a transposed copy of ``a`` is used.
  axis
    Axis along which to apply the permutation (0 = rows, 1 = columns).

  Returns
  -------
  DistributedMatrix
    Matrix with entries resorted along the given axis.
  """
  if axis is None:
    axis = 1
  if axis not in (0, 1):
    raise ValueError(f"axis must be 0 or 1, got {axis}")

  if out is None:
    out = a.transpose()

  rowcol = "C" if axis == 0 else "R"
  shp = out.shape

  def perm2flips(av: Sequence[int]) -> np.ndarray:
    """Convert a permutation vector into a flip representation."""
    av = np.asarray(av, dtype=np.int32)
    bv = 1 + np.arange(len(av), dtype=np.int32)
    cv = np.zeros_like(av, dtype=np.int32)
    for k, a_val in enumerate(av):
      i = int(np.where(a_val == bv)[0][0])
      cv[k] = i
      bv[i] = bv[k]
      bv[k] = a_val
    return cv

  # Normalize indices to int32 permutation
  indices_arr = np.asarray(indices, dtype=np.int32)
  indices_flips = perm2flips(indices_arr)

  # Build 1-based pivot array, repeated along the chosen axis, as int32.
  ipiv0 = np.repeat(
    np.reshape(indices_flips + np.int32(1), (-1, 1)),
    shp[axis],
    axis=axis,
  )
  ipiv0 = np.asfortranarray(ipiv0, dtype=np.int32)

  # ipiv must be distributed, but its *elements* must remain 4-byte integers
  # to satisfy the ScaLAPACK p?lapv2 interface.
  ipiv = core.fromnumpy(ipiv0, rank=0)

  _pxlapv2("F", rowcol, out, ipiv)

  return out.transpose()

triu = partial(copy, which="U")
tril = partial(copy, which="L")

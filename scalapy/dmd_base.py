# -*- coding: UTF-8 -*-

from __future__ import annotations

import logging
from typing import Any, Optional, Tuple

import numpy as np
import scalapy.dmd_utils as ut
import scalapy.routines as rt
import scalapy.core as cr

logger = logging.getLogger(__name__)

# Default values for processing parameters.
_maxdim: int = 32
_restol: float = 1e-3
_epsdiv: float = 1e-6

ScalapyArray = Any


# --------------------------------------------------------------------------- #
# Snapshot matrices
# --------------------------------------------------------------------------- #

def compute_snapshot_matrices(
  data: ScalapyArray,
  delay: int = 1,
  streaming: bool = False,
  ns_init: int = _maxdim,
) -> Tuple[ScalapyArray, ScalapyArray]:
  """
  Build aligned snapshot matrices from a sequence of vectorized snapshots.

  This is the direct distributed analogue of base.compute_snapshot_matrices.
  It uses true slicing, so the global shapes of X1 and X2 are correct.
  """
  if streaming:
    # X1 = data[:, :(ns_init - delay)]
    # X2 = data[:, delay:ns_init]
    X1 = data[:, :(ns_init - delay)]
    X2 = data[:, delay:ns_init]
  else:
    # X1 = data[:, :-delay]
    # X2 = data[:, delay:]
    X1 = data[:, :-delay]
    X2 = data[:, delay:]
  return X1, X2


# --------------------------------------------------------------------------- #
# Mode energy
# --------------------------------------------------------------------------- #

def compute_modes_energy(
  Phi: ScalapyArray,
  Phi_inv: ScalapyArray,
  x: np.ndarray,
) -> np.ndarray:
  """
  Return L2 norm of the projection of a snapshot on each mode.

  Phi      : distributed (n × r)
  Phi_inv  : distributed (r × n)
  x        : local NumPy vector of length n
  """
  x_vec = np.asarray(x).ravel(order="F")

  # b = Phi_inv * x (DMD coefficients)
  b = rt.dot(Phi_inv, x_vec + 0.0j)  # 1D np.ndarray, length r

  # Build distributed matrix with each column j equal to b[j]
  n, _ = Phi.shape
  bext = cr.distribute(
    np.repeat(b.reshape(1, -1), n, axis=0)
  )

  proj = bext * Phi
  proj_l2 = np.linalg.norm(proj.numpy(), ord=2, axis=0)
  return proj_l2


# --------------------------------------------------------------------------- #
# Basis update and rank reduction
# --------------------------------------------------------------------------- #

def checkUpdate(
  U: ScalapyArray,
  x: Any,
  restol: Optional[float] = None,
  epsdiv: Optional[float] = None,
) -> Tuple[ScalapyArray, bool]:
  """
  Update basis U with the normalized residual of x if above threshold.

  U : distributed (n × m)
  x : local snapshot (1D or 2D NumPy, or a distributed column that we gather)
  """
  if restol is None:
    restol = _restol
  if epsdiv is None:
    epsdiv = _epsdiv

  # Convert x to 1D NumPy vector
  if hasattr(x, "numpy"):
    x_vec = np.asarray(x.numpy()).ravel(order="F")
  else:
    x_vec = np.asarray(x).ravel(order="F")

  assert U.shape[0] == x_vec.shape[0]
  xn = np.linalg.norm(x_vec)
  if xn == 0.0:
    return U, False

  # Projection: U (U^T x), all via distributed U and local x_vec
  coeffs = rt.dot(U, x_vec, transA="T")   # shape (m,)
  rec = rt.dot(U, coeffs)                 # shape (n,)

  # Residual, normalized
  xe = (x_vec - rec) * xn / (xn ** 2 + epsdiv ** 2)
  nxe = np.linalg.norm(xe)

  updated = False
  if nxe > restol:
    xe_norm = xe / nxe
    # Append xe_norm as a new distributed basis column
    U = cr.hstack((U, xe_norm))
    updated = True

  return U, updated


def reduceRank(
  U: ScalapyArray,
  G: np.ndarray,
  H: np.ndarray,
  left: int,
  maxdim: Optional[int] = None,
) -> Tuple[ScalapyArray, np.ndarray, np.ndarray]:
  """
  Truncate basis U and local moment matrices G, H using eigendecomposition
  of G. Mirrors base.reduceRank, but keeps G, H as NumPy and redistributes U.

  U    : distributed (n × m)
  G,H  : local NumPy (m × m)
  left : 0 or 1 (same meaning as in base.py)
  """
  if maxdim is None:
    maxdim = _maxdim
  assert left == left ** 2

  eigval, eigvec = np.linalg.eig(G)
  indx = np.argsort(-eigval)
  q = eigvec[:, indx[:maxdim]]  # shape (m, maxdim)

  # Update U in NumPy and redistribute
  U_np = U.numpy()
  U_new_np = U_np @ q
  U_new = cr.distribute(U_new_np)

  # Update G, H locally
  G_new = q.T @ G @ q
  if left == 0:
    H_new = H @ q
  else:
    H_new = q.T @ H

  return U_new, G_new, H_new


# --------------------------------------------------------------------------- #
# Standard DMD (batch)
# --------------------------------------------------------------------------- #

def run_dmd(
  X: ScalapyArray,
  Y: ScalapyArray,
  r: Optional[int] = None,
) -> Tuple[np.ndarray, ScalapyArray, ScalapyArray, np.ndarray]:
  """
  Standard DMD on distributed snapshot matrices X, Y.

  This is the straightforward distributed analogue of base.run_dmd.
  """
  if r is None:
    r = _maxdim

  U, S, Vt = rt.svd(A=X, overwrite_a=False)
  U = U[:, :r]
  S = S[:r]
  Vt = Vt[:r, :]
  V = Vt.T

  Si = cr.distribute(np.diag(1.0 / S))

  # Atilde = U^T Y V S^{-1}
  Atilde = rt.dot(rt.dot(rt.dot(U, Y, transA="T"), V), Si)

  eigs, dW = np.linalg.eig(Atilde.numpy())
  W = cr.distribute(dW)

  # Phi = Y V S^{-1} W
  qq = rt.dot(rt.dot(Y, V), Si)
  YVSi = cr.real2complex(qq)
  Phi = rt.dot(YVSi, W)

  Phi_inv, _ = rt.pinv2(Phi, overwrite_a=False, return_rank=True)

  # Energies for first snapshot
  x0 = X[:, 0].numpy()[:, 0]
  energies = compute_modes_energy(Phi, Phi_inv, x0)

  # Sort by decreasing energy
  ii = np.argsort(-energies)
  energies_sorted = energies[ii]
  eigs_sorted = eigs[ii]

  Phis = rt.resort(Phi, ii + 1, axis=1)
  Phis_inv, _ = rt.pinv2(Phis, overwrite_a=False, return_rank=True)

  return eigs_sorted, Phis, Phis_inv, energies_sorted


# --------------------------------------------------------------------------- #
# Streaming DMD (SDMD)
# --------------------------------------------------------------------------- #

def run_sdmd(
  X: ScalapyArray,
  Y: ScalapyArray,
  datas: ScalapyArray,
  r: Optional[int] = None,
) -> Tuple[np.ndarray, ScalapyArray, ScalapyArray, np.ndarray]:
  """
  Streaming Dynamic Mode Decomposition with incremental basis updates.

  This is a faithful distributed translation of base.run_sdmd:
  - Ux, Uy are maintained distributed (n × m).
  - Second-order moment matrices H, Gx, Gy are maintained as local NumPy
    (m × m) and updated via outer products of reduced coordinates.
  - The final reduced operator Atilde is built in NumPy.
  """
  if r is None:
    r = _maxdim

  # Initial SVDs on X and Y
  Ux0, Sx0, Vxt0 = rt.svd(A=X, overwrite_a=False)
  Uy0, Sy0, Vyt0 = rt.svd(A=Y, overwrite_a=False)

  r0 = min(r, Sx0.shape[0])

  Ux = Ux0[:, :r0]
  Sx = Sx0[:r0].copy()
  Vxt = Vxt0[:r0, :]
  Vx = Vxt.T

  Uy = Uy0[:, :r0]

  # Build inverse singular value matrix of X (for modes)
  Sxi = cr.distribute(np.diag(1.0 / Sx))

  # Initial reduced snapshot matrices
  Xred = rt.dot(Ux, X, transA="T")  # distributed (r0 × ns)
  Yred = rt.dot(Uy, Y, transA="T")  # distributed (r0 × ns)

  _X = Xred.numpy()                 # local (r0 × ns)
  _Y = Yred.numpy()                 # local (r0 × ns)

  # Initial second-order moments (local NumPy, r0 × r0)
  H = _Y @ _X.T
  Gx = _X @ _X.T
  Gy = _Y @ _Y.T

  # Streaming updates over all snapshots in datas
  _, ns = datas.shape
  for k in range(ns - 1):
    # Local snapshots as NumPy 2D, then flatten
    xk = rt.extract_vector(datas, idx=k)
    yk = rt.extract_vector(datas, idx=k + 1)

    Ux, upx = checkUpdate(Ux, xk)
    Uy, upy = checkUpdate(Uy, yk)

    xk_vec = np.asarray(xk).ravel(order="F")
    yk_vec = np.asarray(yk).ravel(order="F")

    _xk = rt.dot(Ux, xk_vec, transA="T")  # shape (m_x,)
    _yk = rt.dot(Uy, yk_vec, transA="T")  # shape (m_y,)

    # If the bases expanded, enlarge Gx, Gy, H accordingly.
    if upx:
      # Add zero column and row to Gx
      Gx = np.pad(Gx, ((0, 1), (0, 1)), mode="constant")
      # Add zero column to H (x-space dimension)
      H = np.pad(H, ((0, 0), (0, 1)), mode="constant")

    if upy:
      # Add zero column and row to Gy
      Gy = np.pad(Gy, ((0, 1), (0, 1)), mode="constant")
      # Add zero row to H (y-space dimension)
      H = np.pad(H, ((0, 1), (0, 0)), mode="constant")

    # Update local moment matrices with rank-1 contributions
    Gx = Gx + np.outer(_xk, _xk)
    Gy = Gy + np.outer(_yk, _yk)
    H = H + np.outer(_yk, _xk)

    # Truncate bases and moment matrices if they exceed rank r
    if Ux.shape[1] > r:
      Ux, Gx, H = reduceRank(Ux, Gx, H, left=0, maxdim=r)

    if Uy.shape[1] > r:
      Uy, Gy, H = reduceRank(Uy, Gy, H, left=1, maxdim=r)

  # Final reduced operator Atilde = Ux^T Uy H Gx^{-1}, all in NumPy.
  UxT_Uy = rt.dot(Ux, Uy, transA="T")  # distributed (m × m)
  UxT_Uy_np = UxT_Uy.numpy()

  Gx_inv = np.linalg.pinv(Gx)
  Atilde = UxT_Uy_np @ H @ Gx_inv

  eigs, W_np = np.linalg.eig(Atilde)
  W = cr.distribute(W_np)

  # Streaming DMD modes Phi = Y Vx Sx^{-1} W (same pattern as run_dmd)
  tmp = rt.dot(Y, Vx)
  YV = rt.dot(tmp, Sxi)
  YV_complex = cr.real2complex(YV)

  Phi = rt.dot(YV_complex, W)
  Phi_inv, _ = rt.pinv2(Phi, overwrite_a=False, return_rank=True)

  # Mode energies from first snapshot of X
  x0 = X[:, 0].numpy()[:, 0]
  energies = compute_modes_energy(Phi, Phi_inv, x0)

  # Sort by decreasing energy
  ii = np.argsort(-energies)
  energies_sorted = energies[ii]
  eigs_sorted = eigs[ii]

  Phis = rt.resort(Phi, ii + 1, axis=1)
  Phis_inv, _ = rt.pinv2(Phis, overwrite_a=False, return_rank=True)

  return eigs_sorted, Phis, Phis_inv, energies_sorted


# --------------------------------------------------------------------------- #
# Reconstruction
# --------------------------------------------------------------------------- #

def reconstruct(
  X: ScalapyArray,
  t: np.ndarray,
  eigs: np.ndarray,
  Phi: ScalapyArray,
  Phi_inv: ScalapyArray,
  use_optimal_snapshot: bool = False,
  itref: int = 0,
) -> ScalapyArray:
  """
  Reconstruct snapshots over time from DMD modes and eigenvalues.

  X        : distributed snapshot matrix used for reconstruction.
  t        : time samples.
  eigs     : eigenvalues (1D).
  Phi      : distributed modes (n × r).
  Phi_inv  : distributed pseudo-inverse of modes (r × n).
  """
  if use_optimal_snapshot:
    # ut.min_proj_error expects NumPy arrays
    itref = int(
      ut.min_proj_error(
        Phi.numpy(),
        Phi_inv.numpy(),
        X.numpy(),
      )
    )

  dt = np.median(t[1:] - t[:-1])
  n = len(t)

  x_ref = X[:, itref].numpy()[:, 0]
  B = rt.dot(Phi_inv, x_ref + 0.0j)  # shape (r,)

  Be = cr.distribute(
    np.repeat(B.reshape(-1, 1), n, axis=1)
  )

  Omega = np.log(eigs) / dt
  trel = t - t[itref]

  # Matrix of exp(Omega_i * trel_j)
  time_kernel = cr.tens_vec_vec(Omega, trel, np.exp)
  time_dynamics = Be * time_kernel

  xrec = cr.real(rt.dot(Phi, time_dynamics))
  return xrec

# -*- coding: UTF-8 -*-
"""Image input, plotting, and basic linear-algebra utilities."""

from __future__ import annotations

import logging
import os
from typing import List, Optional

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from skimage.io import imread

# Configure default logging so status messages are visible if the
# application has not configured logging yet.
if not logging.getLogger().hasHandlers():
  logging.basicConfig(level=logging.INFO, format="%(message)s")

logger = logging.getLogger(__name__)

plt.rcParams.update({"font.size": 8})

# Default values for plotting parameters (currently not used internally)
_npy = 6
_npx = 4
_mx = 3
_my = 4
_figszx = 10
_figszy = 10


def check_directory(
  imgdir: Optional[str] = None,
  ext: str = "tiff",
) -> List[str]:
  """Return sorted list of image files with the given extension in a directory."""
  logger.info("Checking Image Directory...")
  if imgdir is None:
    raise ValueError("The image directory must be provided")
  if os.path.isdir(imgdir):
    img_files = [
      img
      for img in sorted(os.listdir(imgdir))
      if img.endswith(ext)
    ]
    img_count = len(img_files)
    logger.info("Found Image Directory %s", imgdir)
    logger.info("%d %s files found...\n", img_count, ext)
    return img_files
  raise ValueError(f"The directory {imgdir} is not recognized")


def read_image_file(
  fname: Optional[str] = None,
) -> Optional[np.ndarray]:
  """Read an image file and return the data array, or None if it cannot be read."""
  if fname is None:
    logger.error("File name must be provided")
    return None
  try:
    data = imread(fname)
    return data
  except Exception:
    logger.error("Could not read file %s", fname)
    return None


def read_data(
  image_folder: Optional[str] = None,
) -> np.ndarray:
  """Read images from a folder, down-sampled in index, and return a float array."""
  if image_folder is None:
    raise ValueError("The image folder must be provided")

  skip_step = 5
  start_index = 0

  img_files = check_directory(image_folder)

  images: List[np.ndarray] = []
  skip = int(skip_step)
  strt = int(start_index)

  for count, fname in enumerate(img_files):
    if (count % skip) == strt and count > strt:
      percent_complete = 100.0 * count / len(img_files)
      logger.info("Percent Complete: %1.4f", percent_complete)
      image_path = os.path.join(image_folder, fname)
      image = read_image_file(fname=image_path)
      if image is not None:
        images.append(image)

  data = np.asarray(images, dtype=np.float64)
  return data


def plot_snapshts_2d(
  data: np.ndarray,
  t: np.ndarray,
  x: np.ndarray,
  y: np.ndarray,
  npx: int,
  npy: int,
  figszx: float,
  figszy: float,
  figtitle: str,
  vdmin: float,
  vdmax: float,
  cmap,
  label: str,
  figname: Optional[str] = None,
  skip_first: bool = False,
  plot_transpose: bool = False,
) -> None:
  """Plot a grid of 2D snapshots and save the figure to disk."""
  fig0 = plt.figure(figsize=(figszx, figszy))
  fig0.suptitle(figtitle)
  kp = 1
  data_plot = data

  if plot_transpose:
    data_plot = np.transpose(data_plot, (0, 2, 1))
    x, y = y, x

  if skip_first:
    data_iter = data_plot[1:]
    time_offset = 1
  else:
    data_iter = data_plot
    time_offset = 0

  for idx, snapshot in enumerate(data_iter):
    if kp <= npy * npx:
      tp = t[idx + time_offset]
      plt.subplot(npy, npx, kp)
      extent = [x[0], x[-1], y[0], y[-1]]
      plt.imshow(snapshot, vmin=vdmin, vmax=vdmax, extent=extent, aspect="equal")
      plt.set_cmap(cmap)
      plt.title(f" t = {tp:.2f}")
      kp += 1

  plt.tight_layout()
  plt.subplots_adjust(
    top=0.923,
    bottom=0.042,
    left=0.015,
    right=0.985,
    hspace=0.8,
    wspace=0.0,
  )
  if figname is None:
    figname = f"snapshots.{label}.png"
  fig0.savefig(figname)
  plt.close(fig0)


def plot_modes_2d(
  Phi: np.ndarray,
  eigs: np.ndarray,
  ny: int,
  nx: int,
  r: np.ndarray,
  npx: int,
  npy: int,
  mx: int,
  my: int,
  x: np.ndarray,
  y: np.ndarray,
  figszx: float,
  figszy: float,
  figtitle: str,
  vdmin: float,
  vdmax: float,
  cmap,
  label: str,
  energy: Optional[np.ndarray] = None,
  figname: Optional[str] = None,
  skip_first: bool = False,
  plot_transpose: bool = False,
) -> None:
  """Plot real and imaginary parts of spatial modes for a complex basis."""
  fig1 = plt.figure(figsize=(figszx, figszy))
  fig1.suptitle(figtitle)

  Phir = Phi.real.copy()
  Phii = Phi.imag.copy()

  if plot_transpose:
    Phir = np.transpose(Phir, (0, 2, 1))
    Phii = np.transpose(Phii, (0, 2, 1))
    x, y = y, x

  eigsr = eigs.real
  eigsi = eigs.imag
  rho = np.sqrt(eigsr**2 + eigsi**2)
  theta = np.abs(np.arctan2(eigsi, eigsr) * 180.0 / np.pi)

  show_energy = energy is not None
  title_prefix = ""

  if show_energy and energy is not None:
    energy = energy / np.sum(energy)
    title_prefix = "Energy fraction: "

  kp = 1
  idx = np.arange(len(rho))
  rhoold = -1.0
  thetavold = 361.0

  for k, rhov, thetav in zip(idx, rho, theta):
    if show_energy and energy is not None:
      ttle = f"{title_prefix}{energy[k]:.2e}\n"
    else:
      ttle = ""

    if kp > mx * my or ((thetav == thetavold) and (rhov == rhoold)):
      continue

    snapshotr = Phir[k]
    plt.subplot(my, mx, kp)
    vv = np.max(np.abs(snapshotr))
    vmin = -vv
    vmax = vv
    extent = [x[0], x[-1], y[0], y[-1]]
    plt.imshow(snapshotr, vmin=vmin, vmax=vmax, extent=extent, aspect="equal")
    plt.set_cmap("RdBu_r")
    plt.title(f"{ttle}Real ({rhov:.2f},{thetav:.2f})")
    rhoold = rhov
    thetavold = thetav

    kp += 1
    if kp > mx * my:
      continue

    if (np.abs(thetav) > 1e-10) and (np.abs(thetav - 180.0) > 1e-10):
      snapshoti = Phii[k]
      plt.subplot(my, mx, kp)
      vv = np.max(np.abs(snapshoti))
      vmin = -vv
      vmax = vv
      plt.imshow(snapshoti, vmin=vmin, vmax=vmax, extent=extent, aspect="equal")
      plt.set_cmap("RdBu_r")
      plt.title(f"{ttle}Imag ({rhov:.2f},{thetav:.2f})")
      kp += 1

  plt.subplots_adjust(
    top=0.925,
    bottom=0.041,
    left=0.036,
    right=0.984,
    hspace=0.376,
    wspace=0.094,
  )
  if figname is None:
    figname = f"modes.{label}.png"
  fig1.savefig(figname)
  plt.close(fig1)


def plot_modes_ap_2d(
  Phi: np.ndarray,
  eigs: np.ndarray,
  ny: int,
  nx: int,
  r: np.ndarray,
  npx: int,
  npy: int,
  mx: int,
  my: int,
  x: np.ndarray,
  y: np.ndarray,
  figszx: float,
  figszy: float,
  figtitle: str,
  vdmin: float,
  vdmax: float,
  cmap,
  label: str,
  energy: Optional[np.ndarray] = None,
  figname: Optional[str] = None,
  skip_first: bool = False,
  plot_transpose: bool = False,
) -> None:
  """Plot amplitude and phase of spatial modes for a complex basis."""
  fig1 = plt.figure(figsize=(figszx, figszy))
  fig1.suptitle(figtitle)

  Phia = np.sqrt(Phi.real**2 + Phi.imag**2)
  Phip = np.arctan2(Phi.imag, Phi.real) * 180.0 / np.pi

  if plot_transpose:
    Phia = np.transpose(Phia, (0, 2, 1))
    Phip = np.transpose(Phip, (0, 2, 1))
    x, y = y, x

  eigsr = eigs.real
  eigsi = eigs.imag
  rho = np.sqrt(eigsr**2 + eigsi**2)
  theta = np.abs(np.arctan2(eigsi, eigsr) * 180.0 / np.pi)

  show_energy = energy is not None

  if show_energy and energy is not None:
    energy = energy / np.sum(energy)

  kp = 1
  idx = np.arange(len(rho))
  rhoold = -1.0
  thetavold = 361.0

  for k, rhov, thetav in zip(idx, rho, theta):
    if show_energy and energy is not None:
      ttle = f"\nEnergy fraction: {energy[k]:.2e}"
    else:
      ttle = ""

    if kp > mx * my or ((thetav == thetavold) and (rhov == rhoold)):
      continue

    snapshotr = Phia[k]
    plt.subplot(my, mx, kp)
    vv = np.max(np.abs(snapshotr))
    vmin = 0.0
    vmax = vv
    extent = [x[0], x[-1], y[0], y[-1]]
    plt.imshow(snapshotr, vmin=vmin, vmax=vmax, extent=extent, aspect="equal")
    plt.set_cmap("hot_r")
    plt.title(f"Absolute ({rhov:.2f},{thetav:.2f}){ttle}")
    rhoold = rhov
    thetavold = thetav

    kp += 1
    if kp > mx * my:
      continue

    if (np.abs(thetav) > 1e-10) and (np.abs(thetav - 180.0) > 1e-10):
      snapshoti = Phip[k]
      plt.subplot(my, mx, kp)
      vmin = -180.0
      vmax = 180.0
      plt.imshow(snapshoti, vmin=vmin, vmax=vmax, extent=extent, aspect="equal")
      norm = mpl.colors.Normalize(vmin=vmin, vmax=vmax)
      plt.set_cmap("hsv")
      plt.title(f"Phase ({rhov:.2f},{thetav:.2f}){ttle}")
      kp += 1

  plt.subplots_adjust(
    top=0.925,
    bottom=0.041,
    left=0.036,
    right=0.984,
    hspace=0.376,
    wspace=0.094,
  )

  if figname is None:
    figname = f"modes.absphase.{label}.png"
  fig1.savefig(figname)
  plt.close(fig1)

  def _phase_norm(x: np.ndarray) -> np.ndarray:
    return norm(x) % 1.0

  fig2 = plt.figure(figsize=(10.0, 2.0))
  vmin = -180.0
  vmax = 180.0
  xi = np.linspace(vmin, vmax, 1000).reshape(1, -1)
  plt.imshow(_phase_norm(xi), cmap=plt.cm.hsv, extent=[vmin, vmax, 0, 40])
  plt.yticks(np.arange(0, 40, 40), [" "])
  fig2.savefig("cmap.phase.png")
  plt.close(fig2)


def plot_eigs(
  eigs: np.ndarray,
  figszx: float,
  figszy: float,
  figtitle: str,
  label: str,
  figname: Optional[str] = None,
) -> None:
  """Plot eigenvalues in the complex plane and save the figure to disk."""
  fig2 = plt.figure(figsize=(figszx, figszy))
  plt.scatter(eigs.real, eigs.imag, marker="o")
  th = np.linspace(0.0, 2.0 * np.pi, 1000)
  plt.plot(np.cos(th), np.sin(th), color="green", linewidth=0.5)
  plt.title(figtitle)

  if figname is None:
    figname = f"eigenvals.{label}.png"
  fig2.savefig(figname)
  plt.close(fig2)


def min_proj_error(
  Phi: np.ndarray,
  Phi_inv: np.ndarray,
  X: np.ndarray,
) -> float:
  """Return the median index of the minimal projection error over columns of X."""
  errors = []
  for _, Xs in enumerate(X.T):
    dXs = Xs - Phi @ (Phi_inv @ Xs)
    minx = np.min(Xs)
    Xsd = Xs - minx
    Xsd = np.where(Xsd == 0, np.nan, Xsd)

    mx = np.nanmedian(Xsd) + minx
    sx = np.nanstd(Xs) + minx
    mask = np.where(
      np.logical_and(
        Xs > mx - 1.5 * sx,
        Xs > minx + 0.01 * (mx - minx),
      )
    )
    errors.append(np.max(np.abs(dXs[mask] / Xs[mask])))

  errors_arr = np.asarray(errors)
  min_error = np.min(errors_arr)
  min_indices = np.where(errors_arr == min_error)[0]
  return float(np.median(min_indices))

# ++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
"""
Streaming dynamic mode decomposition (sDMD) driver for a 2D fluid-flow dataset.

This script runs a DMD analysis using the run_sdmd routine from
scalapy.dmd_base in an MPI environment, saves numerical results to
NumPy files, and generates diagnostic plots for the original and
reconstructed snapshots, DMD modes, and eigenvalues.
"""

import os
from dataclasses import dataclass
from typing import Any, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
from numpy.random import Generator, default_rng
from mpi4py import MPI

import scalapy
import scalapy.core as cr
import scalapy.dmd_base as bs
import scalapy.dmd_utils as ut
import scalapy.routines as rt

from common import loaded_distributed0

# ++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++

wdir = os.path.dirname(os.path.abspath(__file__))

# ++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++


@dataclass(frozen=True)
class FlowSimulationConfig:
  """Configuration for the fluid-flow DMD analysis and plotting layout."""

  nx: int = 100
  ny: int = 225
  nt: int = 76
  dt: float = 0.02

  x_min: float = -2.0
  x_max: float = 2.0
  y_min: float = -1.0
  y_max: float = 8.0

  max_modes: int = 30

  npx: int = 5
  npy: int = 6
  mx: int = 5
  my: int = 6

  figszx: float = 15.0
  figszy: float = 15.0

  cmap: str = "RdBu"
  label: str = "dmd"


def _save_rank0_outputs(
  eigs: Any,
  energies: Any,
  phi_array: np.ndarray,
  phi_inv_array: np.ndarray,
  data_array: np.ndarray,
  data_rec_array: np.ndarray,
  residual: float,
  x: np.ndarray,
  y: np.ndarray,
  t: np.ndarray,
  config: FlowSimulationConfig,
  outpath: str,
) -> None:
  """Save numerical results and generate diagnostic plots on rank 0."""
  # Persist numerical results
  np.save("sc.eigs.npy", eigs)
  np.save("sc.energies.npy", energies)
  np.save("sc.Phi.npy", phi_array)
  np.save("sc.Phi_inv.npy", phi_inv_array)
  np.save("sc.data.npy", data_array)
  np.save("sc.data_rec.npy", data_rec_array)

  print(
    "Relative residual when projecting initial snapshot on first "
    f"{config.max_modes} modes is {residual}"
  )

  # Energy per mode in the initial snapshot
  fig, ax = plt.subplots(figsize=(6.0, 4.8))
  ax.plot(np.arange(config.max_modes), energies)
  ax.set_xlabel("Mode #")
  ax.set_ylabel("Mode energy")
  ax.set_title("Energy for each mode in the initial snapshot")
  fig.tight_layout()
  fig.savefig("energies.png")
  plt.close(fig)

  # Common visualization range from original data
  vdmin = float(np.min(data_array))
  vdmax = float(np.max(data_array))

  # Original snapshots
  figtitle = "Fluid flow (original snapshots)"
  snapshots = np.reshape(
    data_array, (config.ny, config.nx, config.nt)
  )
  snapshots = np.transpose(snapshots, (2, 0, 1))
  ut.plot_snapshts_2d(
    snapshots,
    t,
    x,
    y,
    config.npx,
    config.npy,
    config.figszx,
    config.figszy,
    figtitle,
    vdmin,
    vdmax,
    config.cmap,
    f"orig.{config.label}",
    figname=os.path.join(
      outpath, f"snapshots.orig.{config.label}.png"
    ),
    plot_transpose=True,
  )

  # Reconstructed snapshots
  figtitle = "Fluid flow (reconstructed snapshots)"
  snapshots_rec = np.reshape(
    data_rec_array, (config.ny, config.nx, config.nt)
  )
  snapshots_rec = np.transpose(snapshots_rec, (2, 0, 1))
  ut.plot_snapshts_2d(
    snapshots_rec,
    t,
    x,
    y,
    config.npx,
    config.npy,
    config.figszx,
    config.figszy,
    figtitle,
    vdmin,
    vdmax,
    config.cmap,
    f"recov.{config.label}",
    figname=os.path.join(
      outpath, f"snapshots.recov.{config.label}.png"
    ),
    plot_transpose=True,
  )

  # DMD modes: real and imaginary parts
  figtitle = (
    "DMD modes, real and imaginary components\n"
    "Energy fractions and eigenvalues"
  )
  modes = np.reshape(
    phi_array, (config.ny, config.nx, config.max_modes)
  )
  modes = np.transpose(modes, (2, 0, 1))
  ut.plot_modes_2d(
    modes,
    eigs,
    config.ny,
    config.nx,
    config.max_modes,
    config.npx,
    config.npy,
    config.mx,
    config.my,
    x,
    y,
    config.figszx,
    config.figszy,
    figtitle,
    vdmin,
    vdmax,
    config.cmap,
    config.label,
    energy=energies,
    figname=os.path.join(
      outpath, f"modes.{config.label}.png"
    ),
    skip_first=False,
    plot_transpose=True,
  )

  # DMD modes: absolute value and phase
  figtitle = (
    "DMD modes, absolute value and phase\n"
    "Energy fractions and eigenvalues"
  )
  ut.plot_modes_ap_2d(
    modes,
    eigs,
    config.ny,
    config.nx,
    config.max_modes,
    config.npx,
    config.npy,
    config.mx,
    config.my,
    x,
    y,
    config.figszx,
    config.figszy,
    figtitle,
    vdmin,
    vdmax,
    config.cmap,
    config.label,
    energy=energies,
    figname=os.path.join(
      outpath, f"modes.absphase.{config.label}.png"
    ),
    skip_first=False,
    plot_transpose=True,
  )
  # DMD eigenvalues
  figtitle = "DMD eigenvalues"
  ut.plot_eigs(
    eigs,
    6,
    6,
    figtitle,
    config.label,
    figname=os.path.join(
      outpath, f"eigenvals.{config.label}.png"
    ),
  )


def run(
  mpi_comm: MPI.Comm,
  mat_dtype: Any = np.float64,
  block_shape: Tuple[int, int] = (2, 2),
  grid_shape: Optional[Tuple[int, int]] = None,
  rng: Optional[Generator] = None,
  inpath: str = ".",
  outpath: str = ".",
) -> None:
  """
  Execute a dynamic mode decomposition analysis using run_sdmd.

  Parameters
  ----------
  mpi_comm:
    MPI communicator used for the distributed computation.
  mat_dtype:
    Placeholder for controlling matrix data type; currently unused.
  block_shape:
    Block shape for the ScaLAPACK distributed grid.
  grid_shape:
    Shape of the process grid; when None, a default is selected.
  rng:
    Optional random number generator; currently unused.
  inpath:
    Directory containing the input NumPy data file.
  outpath:
    Directory where figures and derived data are written.
  """
  # Create new grid context (BLACS context is created automatically)
  grid_ctx = scalapy.blacs.GridContext(
    shape=grid_shape,
    comm=mpi_comm,
  )


  if mpi_comm.rank == 0:
      os.makedirs(outpath, exist_ok=True)

  mpi_comm.Barrier()
  config = FlowSimulationConfig()

  # Distributed-array shape context
  with cr.shape_context(
    context=grid_ctx,
    block_shape=block_shape,
  ):
    mpi_rank = mpi_comm.rank

    fname = os.path.join(inpath, "VORTALL2.npy")
    x = np.linspace(config.x_min, config.x_max, config.nx)
    y = np.linspace(config.y_min, config.y_max, config.ny)
    t = np.linspace(0.0, config.nt * config.dt, config.nt)

    # Data loading: dtype is fixed to float64
    data, _ = loaded_distributed0(
      fname,
      np.dtype("float64"),
    )

    # Snapshot matrices
    X1, X2 = bs.compute_snapshot_matrices(data)

    # Streaming DMD
    eigs, Phi, Phi_inv, energies = bs.run_sdmd(
      X1,
      X2,
      data,
      r=config.max_modes,
    )
    data_rec = bs.reconstruct(X1, t, eigs, Phi, Phi_inv)

    # Projection of initial snapshot on the DMD modes
    proj = cr.real(
      rt.dot(
        Phi,
        rt.dot(
          Phi_inv,
          cr.real2complex(X1),
        ),
      )
    )
    residual = cr.l2norm(X1 - proj) / cr.l2norm(X1)

    # Gather local arrays as NumPy arrays
    dPhi = Phi.numpy()
    dPhi_inv = Phi_inv.numpy()
    ddata = data.numpy()
    ddata_rec = data_rec.numpy()

    # Rank 0 saves results and generates plots
    if mpi_rank == 0:
      _save_rank0_outputs(
        eigs=eigs,
        energies=energies,
        phi_array=dPhi,
        phi_inv_array=dPhi_inv,
        data_array=ddata,
        data_rec_array=ddata_rec,
        residual=residual,
        x=x,
        y=y,
        t=t,
        config=config,
        outpath=outpath,
      )


# ++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++

if __name__ == "__main__":
  rng = default_rng(12345)

  # Create new MPI communicator by cloning COMM_WORLD
  mpi_comm = MPI.COMM_WORLD.Clone()
  inpath = os.path.join(wdir, "input")
  outpath = os.path.join(wdir, "output")

  run(
    mpi_comm=mpi_comm,
    inpath=inpath,
    outpath=outpath,
  )

# ++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++

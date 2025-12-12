#!/usr/bin/env python

"""
Generate F2PY interface files (.pyf) from PBLAS and ScaLAPACK sources.
"""

import glob
import logging
import os
import shutil
import subprocess
from dataclasses import dataclass
from typing import List

from termcolor import colored

from . import scalapack2pyf as s2p

logger = logging.getLogger(__name__)

# Script configuration constants.

SC2PYF: str = "python scalapack2pyf.py"
F2PY: str = "f2py2.7"

PBLAS_SRCDIR: str = "scsource/PBLAS/SRC"
PBLAS_OUTDIR: str = "tmp.pblas"

SCL_SRCDIR: str = "scsource/SRC"
SCL_OUTDIR: str = "tmp.scalapack"

BLACKLIST_FILE: str = "blacklist.txt"


@dataclass(frozen=True)
class InterfaceConfig:
  """
  Configuration for generating interface files for a single source tree.
  """

  source_dir: str
  output_dir: str
  source_pattern: str
  module_name: str
  master_pyf: str
  scan_label: str


def configure_logging() -> None:
  """
  Configure logging for this script if no handlers are already attached.
  """
  root_logger = logging.getLogger()
  if not root_logger.handlers:
    logging.basicConfig(level=logging.INFO, format="%(message)s")


def read_blacklist(path: str = BLACKLIST_FILE) -> List[str]:
  """
  Read the blacklist of routine names to omit from the master pyf files.
  """
  with open(path, encoding="utf-8") as file:
    return file.read().split("\n")


def generate_interface_files(config: InterfaceConfig, blacklist: List[str]) -> None:
  """
  Generate per-routine pyf files and a master pyf file for one source tree.
  """
  shutil.rmtree(config.output_dir)
  os.makedirs(config.output_dir)

  source_glob = os.path.join(config.source_dir, config.source_pattern)
  source_files = glob.glob(source_glob)

  logger.info("Scanning %s - processing %i files", config.scan_label, len(source_files))

  for source_file in source_files:
    base_name = os.path.splitext(os.path.basename(source_file))[0]
    output_file = os.path.join(config.output_dir, f"{base_name}.pyf")
    try:
      s2p.scalapack2pyf(source_file, output_file)
    except s2p.ParseException:
      logger.error("%s: processing %s", colored("FAILURE", "red"), base_name)

  sigfiles: List[str] = []
  sigfiles_glob = os.path.join(config.output_dir, "*.pyf")

  for sigfile in glob.glob(sigfiles_glob):
    fname = os.path.splitext(os.path.basename(sigfile))[0]
    if fname in blacklist:
      logger.info("Not processing blacklisted: %s", fname)
      continue
    sigfiles.append(sigfile)

  try:
    subprocess.check_output(
      [F2PY, "-h", config.master_pyf, *sigfiles, "-m", config.module_name, "--overwrite-signature"],
      stderr=subprocess.STDOUT,
    )
  except Exception as exc:
    logger.error(colored("ERROR", "red"))
    logger.error("%s", exc.output)  # type: ignore[attr-defined]


def main() -> None:
  """
  Run interface generation for PBLAS and ScaLAPACK using the configured sources.
  """
  configure_logging()
  blacklist = read_blacklist()

  pblas_config = InterfaceConfig(
    source_dir=PBLAS_SRCDIR,
    output_dir=PBLAS_OUTDIR,
    source_pattern="*_.c",
    module_name="pblas",
    master_pyf="pblas.pyf",
    scan_label="PBLAS",
  )

  scl_config = InterfaceConfig(
    source_dir=SCL_SRCDIR,
    output_dir=SCL_OUTDIR,
    source_pattern="*.f",
    module_name="scalapack",
    master_pyf="scalapack.pyf",
    scan_label="Scalapack",
  )

  generate_interface_files(pblas_config, blacklist)
  generate_interface_files(scl_config, blacklist)


main()

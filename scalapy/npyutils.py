from os import PathLike
import struct
from typing import Any, BinaryIO, Dict, Tuple, Union

import numpy as np
import numpy.lib.format as npfor


ArrayShape = Tuple[int, ...]
HeaderData = Dict[str, Any]
PathLikeStr = Union[str, PathLike[str]]
HeaderInfo = Tuple[ArrayShape, bool, np.dtype[Any], int]


def read_header_data(fname: PathLikeStr) -> HeaderInfo:
  """
  Read array header information and the offset to the data section.

  Parameters
  ----------
  fname:
    Path to the file containing the header.

  Returns
  -------
  shape:
    Tuple of array dimensions.
  fortran_order:
    True if the array data is stored in Fortran order.
  dtype:
    NumPy dtype of the stored array.
  header_length:
    Byte offset from the start of the file to the beginning of the data.
  """
  with open(fname, "rb") as fp:
    version = npfor.read_magic(fp)
    if version != (1, 0):
      msg = "only support version (1,0) of file format, not %r"
      raise ValueError(msg % (version,))
    shape, fortran_order, dtype = npfor.read_array_header_1_0(fp)
    header_length = fp.tell()
  return shape, fortran_order, dtype, header_length


def write_header_data(fname: PathLikeStr, header_data: HeaderData) -> None:
  """
  Write the magic string and array header to an existing file.

  Parameters
  ----------
  fname:
    Path to the target file, which must already exist.
  header_data:
    Mapping of header fields as produced by pack_header_data().
  """
  version = (1, 0)
  with open(fname, "r+b") as fp:
    fp.write(npfor.magic(*version))
    write_array_header_1_0(fp, header_data)


def pack_header_data(
  shape: ArrayShape,
  fortran_order: bool,
  dtype: Any,
) -> HeaderData:
  """
  Pack array metadata into a header dictionary.

  Parameters
  ----------
  shape:
    Exact tuple of dimension sizes.
  fortran_order:
    True if the array data is stored in Fortran order.
  dtype:
    Any object understood by numpy.dtype.

  Returns
  -------
  HeaderData
    Dictionary containing 'shape', 'fortran_order' and 'descr' entries.
  """
  shape_msg = "`shape` must me a tuple of intergers."
  if type(shape) is not tuple:
    raise TypeError(shape_msg)
  for dim in shape:
    if type(dim) is not int:
      raise TypeError(shape_msg)
  if type(fortran_order) is not bool:
    msg = "`fortran_order` must be boolian."
    raise TypeError(msg)

  header_data: HeaderData = {
    "shape": shape,
    "fortran_order": fortran_order,
    "descr": npfor.dtype_to_descr(np.dtype(dtype)),
  }
  return header_data


def get_header_length(header: Union[HeaderData, str]) -> int:
  """
  Compute the total length of the header including magic and length fields.

  The input can be a header dictionary as produced by pack_header_data()
  or the packed header string as produced by get_header_str().
  """
  if isinstance(header, dict):
    header = get_header_str(header)
  return npfor.MAGIC_LEN + 2 + len(header)


def get_header_str(header_data: HeaderData) -> str:
  """
  Build the padded header string from a header dictionary.

  The header is padded with spaces and a newline so that the array data
  starts at a 4096-byte boundary.
  """
  header_parts = ["{"]
  for key, value in sorted(header_data.items()):
    header_parts.append("'%s': %s, " % (key, repr(value)))
  header_parts.append("}")
  header_str = "".join(header_parts)

  current_header_len = get_header_length(header_str) + 1  # +1 for newline
  topad = 4096 - (current_header_len % 4096)
  padded_header = f"{header_str}{' ' * topad}\n"
  return padded_header


def write_array_header_1_0(fp: BinaryIO, header_data: HeaderData) -> None:
  """
  Write the header for an array using the 1.0 format.

  The header is written so that the array data starts at a 4096-byte
  boundary, which is suitable for memory-mapped access on most systems.

  Parameters
  ----------
  fp:
    Binary file-like object positioned after the magic string.
  header_data:
    Dictionary containing the header fields.
  """
  header_str = get_header_str(header_data)
  header_bytes = header_str.encode("latin1")
  if len(header_bytes) >= (256 * 256):
    raise ValueError("header does not fit inside %s bytes" % (256 * 256))
  header_len_str = struct.pack("<H", len(header_bytes))
  fp.write(header_len_str)
  fp.write(header_bytes)

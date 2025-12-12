"""Routines for parsing ScaLAPACK documentation and generating a PYF file."""

from __future__ import annotations

import logging
import re
import sys
from dataclasses import dataclass
from typing import Literal, Optional, Sequence, TypedDict

logger = logging.getLogger(__name__)


class ParseException(Exception):
  """Raised when parsing a ScaLAPACK routine or its arguments fails."""


class ArgumentDict(TypedDict):
  """Dictionary representation of a routine argument."""

  name: str
  intent: Literal["in", "out", "inout"]
  is_array: bool
  type: Optional[str]


@dataclass
class ArgumentSpec:
  """Structured representation of a routine argument."""

  name: str
  intent: Literal["in", "out", "inout"]
  is_array: bool
  type: Optional[str]

  def to_dict(self) -> ArgumentDict:
    return ArgumentDict(
      name=self.name,
      intent=self.intent,
      is_array=self.is_array,
      type=self.type,
    )


_ARGUMENT_SECTION_RE: re.Pattern[str] = re.compile(
  r"\*  Arguments\n\*  =========\n\*\n"
  r"(.*?)"
  r"("
  r"(\*\n\*  -- )|"
  r"(\*[^\n]*\n\*  \=\=\=+)|"
  r"(\*\n\*  Implemented)|"
  r"(\*\n\*\s+\w+\:\n)"
  r")",
  flags=re.S,
)

_ARGUMENT_LINE_RE: re.Pattern[str] = re.compile(r"^\*  (\w.*)$", flags=re.M)

_C_ROUTINE_NAME_RE: re.Pattern[str] = re.compile(r"void (\w+)_\s*\(")
_FORTRAN_ROUTINE_NAME_RE: re.Pattern[str] = re.compile(r"SUBROUTINE (\w+)\s*\(")

_NAME_RE: re.Pattern[str] = re.compile(r"^(\w+)")
_ARRAY_RE: re.Pattern[str] = re.compile(r"(array|pointer)")
_INPUT_RE: re.Pattern[str] = re.compile(r"(input|workspace)")
_OUTPUT_RE: re.Pattern[str] = re.compile(r"output")

_ATYPE_LIST: list[str] = [
  "LOGICAL",
  "CHARACTER",
  "CHARACTER*1",
  "INTEGER",
  "REAL",
  "DOUBLE PRECISION",
  "COMPLEX",
  "COMPLEX*16",
]

ArgumentList = list[ArgumentDict]
ParseResult = tuple[str, ArgumentList]


def parse_file(filename: str) -> ParseResult:
  """Parse a ScaLAPACK documentation file into routine name and arguments."""
  with open(filename, "r", encoding="utf-8") as file:
    text = file.read()

  funcname = parse_routine_name(text)
  arg_strings = _extract_argument_strings(text)
  args: ArgumentList = [parse_arg(arg) for arg in arg_strings]

  return funcname, args


def parse_routine_name(source: str) -> str:
  """Return the routine name from C or Fortran signature text."""
  match = _C_ROUTINE_NAME_RE.search(source)
  if match is not None:
    return match.group(1)

  match = _FORTRAN_ROUTINE_NAME_RE.search(source)
  if match is not None:
    return match.group(1)

  raise ParseException("Could not find routine name.")


def parse_arg(argstring: str) -> ArgumentDict:
  """Parse a single argument description line into a structured mapping."""
  spec = _parse_argument_spec(argstring)
  return spec.to_dict()


def _parse_argument_spec(argstring: str) -> ArgumentSpec:
  """Parse a single argument description line into an ArgumentSpec."""
  name_match = _NAME_RE.search(argstring)
  if name_match is None:
    raise ParseException(f"Could not parse argument name from: {argstring!r}")
  arg_name = name_match.group(1)

  is_array = _ARRAY_RE.search(argstring) is not None
  is_input = _INPUT_RE.search(argstring) is not None
  is_output = _OUTPUT_RE.search(argstring) is not None

  if is_array:
    intent: Literal["in", "out", "inout"] = "inout"
  else:
    if is_input:
      intent = "inout" if is_output else "in"
    else:
      intent = "out"

  arg_type: Optional[str] = None
  for atype in _ATYPE_LIST:
    if re.search(re.escape(atype), argstring) is not None:
      arg_type = atype

  return ArgumentSpec(
    name=arg_name,
    intent=intent,
    is_array=is_array,
    type=arg_type,
  )


def _extract_argument_strings(text: str) -> list[str]:
  """Extract raw argument description lines from the documentation text."""
  section_match = _ARGUMENT_SECTION_RE.search(text)
  if section_match is None:
    raise ParseException("Could not find argument description.")

  arg_text = section_match.group(1)
  return [match.group(1) for match in _ARGUMENT_LINE_RE.finditer(arg_text)]


def fill_missing(args: ArgumentList) -> None:
  """Fill missing type and intent information based on following arguments."""
  previous: Optional[ArgumentDict] = None

  for arg in reversed(args):
    if arg["type"] is None:
      if previous is None:
        logger.error("Could not match argument type for %r", args)
        raise ParseException("Could not match argument")

      arg["type"] = previous["type"]
      arg["intent"] = previous["intent"]
      arg["is_array"] = previous["is_array"]

    previous = arg


def args_to_fsig(funcname: str, args: ArgumentList) -> str:
  """Render the Fortran subroutine signature for a routine and its arguments."""
  if not args:
    raise ParseException("No arguments found for Fortran signature.")

  fill_missing(args)

  arg_list = ", ".join(arg["name"] for arg in args)
  lines: list[str] = [f"SUBROUTINE {funcname}( {arg_list} )\n"]

  for arg in args:
    if not arg["is_array"]:
      line = "  {type}, intent({intent}) :: {name}\n".format(**arg)
    else:
      line = "  {type}, intent({intent}), dimension(*) :: {name}\n".format(**arg)
    lines.append(line)

  lines.append(f"END SUBROUTINE {funcname}\n")
  return "".join(lines)


def scalapack2pyf(inputfile: str, outputfile: Optional[str] = None) -> None:
  """Generate a PYF-style Fortran interface from a documentation file."""
  funcname, args = parse_file(inputfile)
  sig_pyf = args_to_fsig(funcname, args)

  if outputfile is None:
    print(sig_pyf)
  else:
    with open(outputfile, "w", encoding="utf-8") as file:
      file.write(sig_pyf)


def main(argv: Optional[Sequence[str]] = None) -> int:
  """Entry point for command line use."""
  if argv is None:
    argv = sys.argv

  inputfile = argv[1]

  if len(argv) < 3:
    outputfile = None
  else:
    outputfile = argv[2]

  try:
    scalapack2pyf(inputfile, outputfile)
  except ParseException as exc:
    print(f"Error processing {inputfile}")
    print("  --", exc)
    return 1

  return 0


if __name__ == "__main__":
  logging.basicConfig(level=logging.INFO)
  sys.exit(main())

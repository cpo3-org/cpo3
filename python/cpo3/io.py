"""Problem file input."""

from os import PathLike

from . import bindings
from .problem import Problem


def read_cbf(path: str | PathLike[str]) -> Problem:
    """Read a plain or gzip-compressed continuous LP, SOCP, or SDP in CBF format."""
    return Problem.wrap(bindings._read_cbf(path))


def read_mps(path: str | PathLike[str], *, first_named_set: bool = False) -> Problem:
    """Read a plain or gzip-compressed MPS or QPS file into a sparse problem.

    Files with several named RHS, RANGES, or BOUNDS sets are rejected unless
    ``first_named_set`` keeps the first set of each section.
    """

    return Problem.wrap(bindings._read_mps(path, first_named_set=first_named_set))


def read_sdpa(path: str | PathLike[str]) -> Problem:
    """Read a plain or gzip-compressed sparse SDPA (.dat-s) file."""
    return Problem.wrap(bindings._read_sdpa(path))

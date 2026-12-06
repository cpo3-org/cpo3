import gzip
from pathlib import Path

import cpo3
import pytest


@pytest.mark.parametrize("compressed", [False, True])
def test_read_sdpa(tmp_path: Path, compressed: bool) -> None:
    # Minimize t with [[t, 1], [1, 2]] positive semidefinite.
    data = b"1\n1\n2\n1\n0 1 1 2 -1\n0 1 2 2 -2\n1 1 1 1 1\n"
    path = tmp_path / ("small.dat-s.gz" if compressed else "small.dat-s")
    path.write_bytes(gzip.compress(data) if compressed else data)
    solution = cpo3.solve(cpo3.io.read_sdpa(path))
    assert solution.status is cpo3.SolverStatus.SOLVED
    assert solution.x[0] == pytest.approx(0.5)


def test_sdpa_error_includes_path_and_line(tmp_path: Path) -> None:
    path = tmp_path / "invalid.dat-s"
    path.write_text("1\n1\n-2\n1\n1 1 1 2 1\n")
    with pytest.raises(ValueError, match=r"invalid\.dat-s: SDPA line 5: off-diagonal"):
        cpo3.io.read_sdpa(path)

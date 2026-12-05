import gzip
from pathlib import Path

import cpo3
import pytest


@pytest.mark.parametrize("compressed", [False, True])
def test_read_cbf(tmp_path: Path, compressed: bool) -> None:
    # Minimize t subject to (t, 3, 4) in the second-order cone.
    source = b"""VER
2
OBJSENSE
MIN
VAR
1 1
F 1
CON
3 1
Q 3
OBJACOORD
1
0 1
ACOORD
1
0 0 1
BCOORD
2
1 3
2 4
"""
    path = tmp_path / ("model.cbf.gz" if compressed else "model.cbf")
    path.write_bytes(gzip.compress(source) if compressed else source)
    solution = cpo3.solve(cpo3.io.read_cbf(path))
    assert solution.status is cpo3.SolverStatus.SOLVED
    assert solution.x[0] == pytest.approx(5.0)

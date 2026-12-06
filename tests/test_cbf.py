import gzip
from math import sqrt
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


@pytest.mark.parametrize("diagonalize_psd_blocks", [False, True])
def test_read_small_sdp(tmp_path: Path, diagonalize_psd_blocks: bool) -> None:
    # Minimize tr(X) + X₀₁ with X ⪰ 0, X₀₁ = t and [[1, t-2], [t-2, 1]] ⪰ 0.
    # Thus 1 ≤ t ≤ 3 and tr(X) ≥ 2t, with equality at t = 1 and X all ones.
    path = tmp_path / "small.cbf"
    path.write_text("""VER
3
OBJSENSE
MIN
PSDVAR
1
2
VAR
1 1
F 1
PSDCON
1
2
CON
1 1
L= 1
OBJFCOORD
3
0 0 0 1
0 0 1 0.5
0 1 1 1
FCOORD
1
0 0 1 0 0.5
ACOORD
1
0 0 -1
HCOORD
1
0 0 0 1 1
DCOORD
3
0 0 0 1
0 1 0 -2
0 1 1 1
""")
    problem = cpo3.io.read_cbf(path)
    settings = cpo3.Settings(
        presolve=False, diagonalize_psd_blocks=diagonalize_psd_blocks
    )
    solution = cpo3.solve(problem, settings=settings)
    assert solution.status is cpo3.SolverStatus.SOLVED
    assert solution.x == pytest.approx([1.0, 1.0, sqrt(2), 1.0], abs=1e-6)
    assert solution.info.pobj == pytest.approx(3.0, abs=1e-7)
    assert solution.info.dobj == pytest.approx(3.0, abs=1e-7)

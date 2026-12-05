# Benchmark data

The `data/` directory contains 487 of the original 511 problems as
gzip-compressed MPS files. Quadratic objectives use the `QUADOBJ` section.

| Collection | Directory | Problems | Source |
| --- | --- | ---: | --- |
| Netlib | `data/netlib` | 98 | [Netlib LP collection](https://www.netlib.org/lp/data/) |
| Kennington | `data/kennington` | 16 | [Netlib Kennington collection](https://www.netlib.org/lp/data/kennington/) |
| Maros–Mészáros | `data/maros-meszaros` | 138 | [Convex QP collection](https://www.doc.ic.ac.uk/~im/#DATA) |
| QPLIB | `data/qplib` | 16 | [QPLIB](https://qplib.zib.de/) |
| MIPLIB | `data/miplib` | 219 | [MIPLIB 2017 benchmark set, version 2](https://miplib.zib.de/download.html) |

## Preparation

Run `cargo benchmark fetch netlib/afiro` for one problem or
`cargo benchmark fetch netlib` for the full collection. The command downloads
from Netlib, verifies each expanded MPS against `netlib.sha256`, and caches it
as `benchmark/.cache/netlib/<NAME>.mps.gz`. Subsequent runs reuse cached files.

Fetching requires `curl` and a C compiler (`cc`) for Netlib's EMPS expander.
QAP8, QAP12, QAP15, TRUSS and STOCFOR3 use Netlib's Fortran generators and
require `gfortran`. The TRUSS and STOCFOR3 bundles also use `sh` and `sed`.

Run `cargo benchmark fetch kennington` for all 16 problems or
`cargo benchmark fetch kennington/ken-07` for one. The command decompresses
Netlib's gzip files, expands them with EMPS, and verifies the MPS files against
`kennington.sha256` before caching them in `benchmark/.cache/kennington/`.

Run `cargo benchmark fetch maros-meszaros/qafiro` for one quadratic problem or
`cargo benchmark fetch maros-meszaros` for all 138. The command uses `curl` and
`unzip` to read the requested QPS files from the authors’ three ZIP archives.
It converts DOS line endings to LF, verifies each file against
`maros-meszaros.sha256`, and caches it in `benchmark/.cache/maros-meszaros/`.
The authors' `EXDATA.QPS` uses `values` on its `NAME` line. The existing
`EXDATA.mps.gz` fixture uses `EXDATA` and adds comments. The two files are
byte-identical from `ROWS` through `ENDATA`.

- Netlib contains the main LP collection, excluding the separate infeasible set.
  Kennington files were expanded into standard MPS format.
- Maros–Mészáros files preserve the original QPS contents.
- QPLIB and MIPLIB problems are continuous relaxations: integrality is removed
  while variable bounds are preserved. Integer optima are not reference optima
  for these relaxations.
- QPLIB conversion preserves the supplied triangular Hessian coefficients
  without halving off-diagonal entries; starting points are omitted.
- Solver-reported objectives omit constant objective offsets.

## QPLIB attribution

QPLIB data is licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
Source: Fabio Furini et al., *QPLIB: A Library of Quadratic Programming Instances*,
Mathematical Programming Computation (2018),
[doi:10.1007/s12532-018-0147-4](https://doi.org/10.1007/s12532-018-0147-4).
The transformations applied to these instances are described above.

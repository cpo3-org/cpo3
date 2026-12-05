# Benchmark data

The instruction benchmarks read compressed files from `fixtures/`.
SC50A, LOTFI, AFIRO and SCFXM1 come from Netlib. PRIMALC5, QAFIRO and
CVXQP1_S come from Maros–Mészáros and use the MPS `QUADOBJ` section.
The CBLIB fixtures [`sambal`](https://cblib.zib.de/download/all/sambal.cbf.gz)
and [`nql30`](https://cblib.zib.de/download/all/nql30.cbf.gz) have 13 and 900
second-order cone blocks on constraints, respectively.
[`chainsing-1000-3`](https://cblib.zib.de/download/all/chainsing-1000-3.cbf.gz)
has 998 three-dimensional rotated cone blocks on variables.
These archives are included under the [CBLIB data license](fixtures/CBLIB-LICENSE.txt).

Use `cargo benchmark fetch` for other problems or a full collection.

| Collection | Problems | Source |
| --- | ---: | --- |
| `netlib` | 98 | [Netlib LP collection](https://www.netlib.org/lp/data/) |
| `kennington` | 16 | [Netlib Kennington collection](https://www.netlib.org/lp/data/kennington/) |
| `maros-meszaros` | 138 | [Convex QP collection](https://www.doc.ic.ac.uk/~im/#DATA) |
| `qplib` | 19 | [QPLIB](https://qplib.zib.de/) |
| `miplib` | 240 | [MIPLIB 2017 benchmark set, version 2](https://miplib.zib.de/download.html) |
| `cblib` | 934 | [Continuous CBLIB problems](https://cblib.zib.de/download/all/) |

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
The authors' `EXDATA.QPS` uses `values` on its `NAME` line.

Run `cargo benchmark fetch qplib` for all 19 convex continuous QPs or
`cargo benchmark fetch qplib/QPLIB_8790` for one. The command downloads the
original `.qplib` files from [QPLIB](https://qplib.zib.de/), converts them to
MPS, and verifies them against `qplib.sha256` before caching them in
`benchmark/.cache/qplib/`.

Run `cargo benchmark fetch miplib` for the 240 continuous relaxations in the
[MIPLIB 2017 benchmark set, version 2](https://miplib.zib.de/download.html),
or `cargo benchmark fetch miplib/air05` for one. The full fetch downloads
one ZIP archive and uses `unzip`. A single-problem fetch downloads only that
instance. The command verifies each expanded MPS against `miplib.sha256`
before caching it in `benchmark/.cache/miplib/`.

Run `cargo benchmark fetch cblib` for the 934 continuous problems (5.4 GiB),
or `cargo benchmark fetch cblib/nql30` for one. These models declare zero
integer variables in CBF. The command downloads their original `.cbf.gz`
files from the [CBLIB catalogue](https://cblib.zib.de/download/all/), verifies
the compressed bytes against `cblib.sha256`, and caches them in
`benchmark/.cache/cblib/`. See the
[source notes](https://cblib.zib.de/download/readme.txt) and
[CBLIB data license](https://cblib.zib.de/).

- Netlib contains the main LP collection, excluding the separate infeasible set.
  Kennington files were expanded into standard MPS format.
- Maros–Mészáros files preserve the original QPS contents.
- MIPLIB problems use continuous relaxations with the original variable bounds.
  The conversion writes explicit bounds for binary variables, including those
  declared only by integer markers, and numbers rows and columns in source order.
  Integer optima do not give reference optima for these relaxations.
- All 19 QPLIB models already have continuous variables. Conversion preserves
  their bounds and the supplied triangular Hessian coefficients, including
  off-diagonal entries, and omits starting points.
- Solver-reported objectives omit constant objective offsets.

## QPLIB attribution

QPLIB data is licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
Source: Fabio Furini et al., *QPLIB: A Library of Quadratic Programming Instances*,
Mathematical Programming Computation (2018),
[doi:10.1007/s12532-018-0147-4](https://doi.org/10.1007/s12532-018-0147-4).
The transformations applied to these instances are described above.

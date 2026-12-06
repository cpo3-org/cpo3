# Benchmark data

CI runs the [instruction benchmarks](bench-run.rs) against [checked-in fixtures](fixtures/)
from Netlib, Maros–Mészáros and CBLIB. The [CBLIB data license](fixtures/CBLIB-LICENSE.txt)
applies to its fixtures.

## Fetching problems

```sh
cargo benchmark fetch netlib/afiro  # one problem
cargo benchmark fetch netlib        # the whole collection
```

The command verifies SHA-256 checksums and reuses files in
`benchmark/.cache/<collection>/`. CBLIB uses the original `.cbf.gz` files
(5.4 GiB for the full collection). SDPLIB uses sparse SDPA `.dat-s` files.
The other collections use `.mps.gz`.

| Collection       | Problems | Source                                                                       |
|------------------|---------:|------------------------------------------------------------------------------|
| `netlib`         |       98 | [Netlib LP collection](https://www.netlib.org/lp/data/)                      |
| `kennington`     |       16 | [Netlib Kennington collection](https://www.netlib.org/lp/data/kennington/)   |
| `maros-meszaros` |      138 | [Convex QP collection](https://www.doc.ic.ac.uk/~im/#DATA)                   |
| `qplib`          |       19 | [QPLIB](https://qplib.zib.de/)                                               |
| `miplib`         |      240 | [MIPLIB 2017 benchmark set, version 2](https://miplib.zib.de/download.html)  |
| `cblib`          |      934 | [Continuous CBLIB problems](https://cblib.zib.de/download/all/)              |
| `sdplib`         |       92 | [Brian Borchers’ SDPLIB 1.2](http://euler.nmt.edu/~brian/sdplib/sdplib.html) |

Downloads require `curl`. Netlib and Kennington use `cc`. Five Netlib
generators also need `gfortran` (QAP8, QAP12, QAP15, TRUSS and STOCFOR3),
and the last two use `sh` and `sed`. Maros–Mészáros, SDPLIB and full MIPLIB downloads
require `unzip`.

MIPLIB instances are continuous relaxations with the original variable bounds.
The solver omits constant objective offsets when reporting objective values.

The fetcher converts the continuous convex QPs from Fabio Furini et al.’s QPLIB
collection to MPS, preserving bounds and Hessians and omitting starting points.
[QPLIB paper](https://doi.org/10.1007/s12532-018-0147-4) · [CC BY 4.0 license](https://creativecommons.org/licenses/by/4.0/).

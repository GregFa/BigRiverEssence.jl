# AJIVE reference fixture

[generate_reference.py](generate_reference.py) fits mvlearn 0.5.0 to three noisy synthetic blocks. Data seed 140 generates 24 aligned samples with 6, 8 and 10 features. Fit seed 77, initial ranks `[2, 3, 4]` and 1,000 draws per bound give joint rank 1 and individual ranks `[1, 2, 3]`.

The headerless CSVs store samples in rows. Columns 1–6, 7–14 and 15–24 hold successive blocks in `X.csv` (input), `J.csv` (joint), `I.csv` (individual) and `E.csv` (residual after centering). The other two files contain the joint score basis and the three Step-1 thresholds. [Julia tests](../../ajive_test.jl) compare projectors to allow arbitrary signs.

To regenerate these files, use the [validation environment](../../../validation/README.md) and run the following command from the repository root. It overwrites the six CSVs.

```sh
OPENBLAS_NUM_THREADS=1 "$PY" test/Data/AJIVE/generate_reference.py
```

# Removed clusters in planar fractal percolation have disjoint closures

Yitzchak Shmalo

## Abstract

In planar fractal percolation every square is cut into N² squares, each kept with probability p, and this is repeated inside the kept squares. The removed squares form clusters according to whether they share pieces of their sides. We prove that for every N ≥ 2 and every p∈(0,1), almost surely any two distinct clusters have disjoint closures. In particular their outer boundaries never touch, which was asked by Liu and Zhuang. It follows that for every p ≥ p_c, including p=p_c, the limit set contains a topological Sierpiński carpet with positive probability, and almost surely when it is not empty. The proof of separation uses no information on the phase diagram. It compares connections that need small squares inside a region with connections that need small squares outside it, and removes the remaining contacts by a bounded change of the configuration.

Paper: [fractal-percolation-separation.pdf](fractal-percolation-separation.pdf)

DOI: [10.5281/zenodo.25641015](https://doi.org/10.5281/zenodo.25641015)

## Code

`code/simulate.py` draws the sample pictures and computes the gap data in `data/gaps.csv`.

```
pip install -r requirements.txt
python code/simulate.py out
```

The run takes about six minutes on a Mac mini and writes `gaps.csv`, `gaps.pdf` and the sample pictures to `out/`.
A run with numpy 2.0.2, scipy 1.13.1, matplotlib 3.9.4 and Pillow 11.3.0 reproduced `data/gaps.csv` and the
sample pictures byte for byte.

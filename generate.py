#!/usr/bin/env python3
"""DE track input: real counts of one cell type with a random treatment label and known effects
added by binomial thinning (registered report §3.5; Lee & Han 2024, Gerard 2020).

    python generate.py --cxg_h5ad hao2021.h5ad --output_dir D --name N \
        [--cell_type "CD14 Mono"] [--n_cells 0] [--design cell|donor] [--fraction 0.05] [--seed 0]

1. Keep the cells of --cell_type (obs["celltype.l2"]), optionally a random --n_cells of them, the
   donors with at least --min_donor_cells of those, and the genes with a count in at least
   --min_frac of the cells. Counts: raw/X.
2. Treatment 0/1 with probability 0.5, per cell (--design cell) or per donor (--design donor;
   redrawn until each arm has two donors or more).
3. --fraction of the genes get a log2 fold change: |β| uniform in [--lfc_min, --lfc_max], random
   sign. β > 0: each count y of the gene in the control cells becomes Binomial(y, 2^-|β|); β < 0:
   the same in the treated cells. --fraction 0 is a null dataset.

Writes {name}.h5ad (X: counts, int32 CSR; obs: donor, treatment; uns["de"]: the settings) and
{name}_truth.tsv (gene_id, log2fc: β of treated against control, 0 for an unchanged gene).
The same arguments give the same files.
"""

import argparse
from pathlib import Path

import anndata as ad
import h5py
import numpy as np
import pandas as pd
import scipy.sparse as sp


def thin(x, beta, treated, rng):
    """x: cells x genes counts (CSC, modified in place); beta per gene; treated: bool per cell."""
    for j in np.flatnonzero(beta):
        lo, hi = x.indptr[j], x.indptr[j + 1]
        hit = treated[x.indices[lo:hi]] == (beta[j] < 0)  # the arm that must be lower
        x.data[lo:hi][hit] = rng.binomial(x.data[lo:hi][hit], 2.0 ** -abs(beta[j]))
    x.eliminate_zeros()
    return x


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cxg_h5ad", required=True)
    p.add_argument("--output_dir", required=True)
    p.add_argument("--name", required=True)
    # nargs: omnibenchmark passes a parameter value unquoted, so "CD14 Mono" arrives as two words
    p.add_argument("--cell_type", nargs="+", default=["CD14", "Mono"])
    p.add_argument("--n_cells", type=int, default=0, help="0: all cells of the type")
    p.add_argument("--design", choices=["cell", "donor"], default="donor")
    p.add_argument("--fraction", type=float, default=0.05)
    # ponytail: the report leaves the distribution of β open (⟨distribution⟩); uniform until it is fixed
    p.add_argument("--lfc_min", type=float, default=0.5)
    p.add_argument("--lfc_max", type=float, default=1.5)
    p.add_argument("--min_donor_cells", type=int, default=50)
    p.add_argument("--min_frac", type=float, default=0.01, help="a gene is kept if this share of the cells has a count")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    a.cell_type = " ".join(a.cell_type)
    rng = np.random.default_rng(a.seed)

    with h5py.File(a.cxg_h5ad, "r") as f:
        obs = ad.io.read_elem(f["obs"])
        cells = np.flatnonzero(obs["celltype.l2"].astype(str) == a.cell_type)
        if a.n_cells and a.n_cells < len(cells):
            cells = np.sort(rng.choice(cells, a.n_cells, replace=False))
        donor = obs["donor_id"].astype(str).to_numpy()[cells]
        per = pd.Series(donor).value_counts()
        keep = np.isin(donor, per.index[per >= a.min_donor_cells])
        cells, donor = cells[keep], donor[keep]
        x = ad.io.sparse_dataset(f["raw/X"])[cells]
        genes = ad.io.read_elem(f["raw/var"]).index.astype(str).to_numpy()
    assert np.array_equal(x.data, np.round(x.data)), "raw/X is not counts"
    x = sp.csc_matrix(x, dtype=np.int32)
    expressed = np.diff(x.indptr) >= a.min_frac * x.shape[0]
    x, genes = x[:, expressed], genes[expressed]

    donors = np.unique(donor)
    assert len(donors) >= 4, f"{len(donors)} donors with {a.min_donor_cells} cells or more: too few"
    if a.design == "cell":
        treated = rng.random(len(cells)) < 0.5
    else:
        while True:
            arm = rng.random(len(donors)) < 0.5
            if 2 <= arm.sum() <= len(donors) - 2:
                break
        treated = arm[np.searchsorted(donors, donor)]

    beta = np.zeros(len(genes))
    changed = rng.choice(len(genes), round(a.fraction * len(genes)), replace=False)
    beta[changed] = rng.uniform(a.lfc_min, a.lfc_max, len(changed)) * rng.choice([-1, 1], len(changed))
    x = thin(x, beta, treated, rng)

    out = Path(a.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    adata = ad.AnnData(
        X=sp.csr_matrix(x),
        obs=pd.DataFrame({"donor": donor, "treatment": treated.astype(np.int32)}, index=obs.index.astype(str)[cells]),
        var=pd.DataFrame(index=genes),
        uns={"de": {k: v for k, v in vars(a).items() if k not in ("cxg_h5ad", "output_dir", "name")}},
    )
    adata.write_h5ad(out / f"{a.name}.h5ad", compression="gzip")
    pd.DataFrame({"gene_id": genes, "log2fc": beta}).to_csv(out / f"{a.name}_truth.tsv", sep="\t", index=False)
    print(f"{a.name}: {adata.n_obs} cells, {adata.n_vars} genes, {len(donors)} donors, design {a.design}: "
          f"{int(treated.sum())} treated cells, {len(changed)} changed genes")


def selftest():
    """Thinning lowers only the changed genes, only in the right arm, by about 2^-|β|."""
    rng = np.random.default_rng(0)
    x = sp.csc_matrix(rng.poisson(50, (4000, 3)).astype(np.int32))
    treated = np.arange(4000) < 2000
    before = x.toarray()
    after = thin(x.copy(), np.array([1.0, 0.0, -2.0]), treated, rng).toarray()
    assert (after[treated, 0] == before[treated, 0]).all() and (after[:, 1] == before[:, 1]).all() and (after[~treated, 2] == before[~treated, 2]).all()
    assert abs(after[~treated, 0].sum() / before[~treated, 0].sum() - 0.5) < 0.01
    assert abs(after[treated, 2].sum() / before[treated, 2].sum() - 0.25) < 0.01
    print("selftest ok")


if __name__ == "__main__":
    import sys
    selftest() if "--selftest" in sys.argv else main()

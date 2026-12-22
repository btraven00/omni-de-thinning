# omni-de-thinning

Omnibenchmark module for the differential expression track of [sc-brrr](https://github.com/btraven00/sc-brrr): real counts of one cell type, a random treatment label per cell or per donor (Lee & Han 2024), and known log2 fold changes added by binomial thinning (Gerard 2020). `--fraction 0` gives a null dataset.

Input `--cxg_h5ad`: a CELLxGENE h5ad with counts in `raw/X` and `obs["celltype.l2"]`, `obs["donor_id"]` (Hao et al. 2021).

Outputs: `{name}.h5ad` (`X` counts, `obs["donor"]`, `obs["treatment"]`, `uns["de"]` the settings) and `{name}_truth.tsv` (`gene_id`, `log2fc`; 0 for an unchanged gene). The same arguments give the same files.

Arguments and defaults: the docstring of `generate.py`. Self-test: `python generate.py --selftest`.

Open choice: the distribution of the effect size is not fixed by the registered report yet; uniform in `[--lfc_min, --lfc_max]` (0.5 to 1.5) with a random sign until it is.

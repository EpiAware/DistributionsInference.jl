Release notes live in [GitHub Releases](https://github.com/EpiAware/DistributionsInference.jl/releases), generated from the pull requests merged into each release.

## 0.2.0 (breaking)

- Julia 1.12 is the new minimum.
- Requires ComposedDistributions 0.2, ModifiedDistributions 0.2 and EpiAwareADTools 0.2.4 or later.
- `parameter_rows` on a standalone modified distribution now names native parameters from the leaf's own field names, as ComposedDistributions does.
  `Gamma` rows are `:alpha` and `:theta` (were `:shape` and `:scale`), and `Uniform` rows are `:a` and `:b` (were `:lower` and `:upper`).
  Priors passed to `with_priors` must use the new names.
- The ComposedDistributions extension reads `composed_to_table` in place of the removed `params_table`.

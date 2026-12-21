# Bijectors extension

`DistributionsInferenceBijectorsExt` is loaded automatically when Bijectors is available alongside DistributionsInference. It supplies the bijector for each prior. The fit then runs on an unconstrained flat vector through `to_unconstrained` and `to_constrained`.

## Public API

The extension's docstrings render here.

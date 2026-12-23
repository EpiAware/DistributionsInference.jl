# [ReparameterisedDistributions extension](@id extension-reparameterised-distributions)

`DistributionsInferenceReparameterisedDistributionsExt` is loaded automatically when ReparameterisedDistributions is available alongside DistributionsInference.
It makes any distribution built by `reparameterise` fittable in its own parameters.
A negative binomial built with `reparameterise(NegativeBinomial; mean = 1.5, dispersion = 0.5)` reports the rows `:dispersion` and `:mean`, and a fitted result is read back as the same kind of distribution.
The support of each row comes from `parameter_support`, so no family is listed in this package.

## Public API

The extension's docstrings render here.

```@autodocs
Modules = [Base.get_extension(DistributionsInference, :DistributionsInferenceReparameterisedDistributionsExt)]
```

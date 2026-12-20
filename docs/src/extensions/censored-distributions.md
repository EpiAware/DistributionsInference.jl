# [CensoredDistributions extension](@id extension-censored-distributions)

`DistributionsInferenceCensoredDistributionsExt` is loaded automatically when CensoredDistributions is available alongside DistributionsInference.
It makes censored and interval-censored distributions fittable.
The rows come from the wrapped distribution, and `reconstruct_rows` rebuilds the censoring around the fitted parameters.

## Public API

The extension's docstrings render here.

```@autodocs
Modules = [Base.get_extension(DistributionsInference, :DistributionsInferenceCensoredDistributionsExt)]
```

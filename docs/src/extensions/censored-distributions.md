# [CensoredDistributions extension](@id extension-censored-distributions)

`InferenceAdaptersCensoredDistributionsExt` is loaded automatically when CensoredDistributions is available alongside InferenceAdapters.
It makes censored and interval-censored distributions fittable.
The rows come from the wrapped distribution, and `reconstruct_rows` rebuilds the censoring around the fitted parameters.

## Public API

```@autodocs
Modules = [Base.get_extension(InferenceAdapters, :InferenceAdaptersCensoredDistributionsExt)]
```

# [ModifiedDistributions extension](@id extension-modified-distributions)

`DistributionsInferenceModifiedDistributionsExt` is loaded automatically when ModifiedDistributions is available alongside DistributionsInference.
It makes modified distributions fittable.
Effect, thinning and tilting layers report their parameters as rows, and the layers are kept when the distribution is rebuilt.

## Public API

The extension's docstrings render here.

```@autodocs
Modules = [Base.get_extension(DistributionsInference, :DistributionsInferenceModifiedDistributionsExt)]
```

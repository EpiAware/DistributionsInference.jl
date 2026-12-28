# [ModifiedDistributions extension](@id extension-modified-distributions)

`InferenceAdaptersModifiedDistributionsExt` is loaded automatically when ModifiedDistributions is available alongside InferenceAdapters.
It makes modified distributions fittable.
Effect, thinning and tilting layers report their parameters as rows, and the layers are kept when the distribution is rebuilt.

## Public API

```@autodocs
Modules = [Base.get_extension(InferenceAdapters, :InferenceAdaptersModifiedDistributionsExt)]
```

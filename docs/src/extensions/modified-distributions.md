# [ModifiedDistributions extension](@id extension-modified-distributions)

`InferenceAdaptersModifiedDistributionsExt` is loaded automatically when ModifiedDistributions is available alongside InferenceAdapters.
It makes modified distributions fittable.
Effect, thinning and tilting layers report their parameters as rows, and the layers are kept when the distribution is rebuilt.
The scale and shift of `affine`, the chance of `thin` and the rate of `tilt` are known unless they are given a prior by name:

```julia
@uncertain affine(Gamma(alpha ~ LogNormal(0.7, 0.2), 1.0); scale ~ LogNormal(0.0, 0.3))
```

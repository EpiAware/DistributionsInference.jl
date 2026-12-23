# [ConvolvedDistributions extension](@id extension-convolved-distributions)

`DistributionsInferenceConvolvedDistributionsExt` is loaded automatically when ConvolvedDistributions is available alongside DistributionsInference.
It makes sums (`convolved`), differences (`difference`) and sums of a random number of terms (`compound`) fittable through their components.
Shared components appear once in the parameter rows.

## Public API

```@autodocs
Modules = [Base.get_extension(DistributionsInference, :DistributionsInferenceConvolvedDistributionsExt)]
```

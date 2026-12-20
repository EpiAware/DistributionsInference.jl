# [ComposedDistributions extension](@id extension-composed-distributions)

`DistributionsInferenceComposedDistributionsExt` is loaded automatically when ComposedDistributions is available alongside DistributionsInference.
It makes composed trees fittable, including truncated trees and bare uncertain leaves.
Parameters are named by edge, and records are scored through `logpdf` with step-keyed batches converted once.

## Public API

The extension's docstrings render here.

```@autodocs
Modules = [Base.get_extension(DistributionsInference, :DistributionsInferenceComposedDistributionsExt)]
```

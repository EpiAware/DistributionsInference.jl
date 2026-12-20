# [Wren extension](@id extension-wren)

`DistributionsInferenceWrenExt` is loaded automatically when Wren is available alongside DistributionsInference.
It builds a Wren model from a fittable distribution with `distribution_to_wren`.
The fit uses the same parameter rows as the other backends.

## Public API

The extension's docstrings render here.

```@autodocs
Modules = [Base.get_extension(DistributionsInference, :DistributionsInferenceWrenExt)]
```

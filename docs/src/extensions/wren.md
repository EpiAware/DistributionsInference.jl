# [Wren extension](@id extension-wren)

`InferenceAdaptersWrenExt` is loaded automatically when Wren is available alongside InferenceAdapters.
It builds a Wren model from a fittable distribution with `to_wren`.
The fit uses the same parameter rows as the other backends.

## Public API

```@autodocs
Modules = [Base.get_extension(InferenceAdapters, :InferenceAdaptersWrenExt)]
```

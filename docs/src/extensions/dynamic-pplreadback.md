# [DynamicPPL readback extension](@id extension-dynamic-pplreadback)

`DistributionsInferenceDynamicPPLReadbackExt` is loaded automatically when DynamicPPL is available alongside DistributionsInference.
It reads draws from a fitted Turing model back into a distribution with `from_inference`.

## Public API

```@autodocs
Modules = [Base.get_extension(DistributionsInference, :DistributionsInferenceDynamicPPLReadbackExt)]
```

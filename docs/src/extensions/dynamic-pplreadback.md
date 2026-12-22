# [DynamicPPL readback extension](@id extension-dynamic-pplreadback)

`DistributionsInferenceDynamicPPLReadbackExt` is loaded automatically when DynamicPPL is available alongside DistributionsInference.
It reads draws from a fitted Turing model back into a distribution with `inference_to_distribution`.

## Public API

```@autodocs
Modules = [Base.get_extension(DistributionsInference, :DistributionsInferenceDynamicPPLReadbackExt)]
```

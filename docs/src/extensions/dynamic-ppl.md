# [DynamicPPL extension](@id extension-dynamic-ppl)

`DistributionsInferenceDynamicPPLExt` is loaded automatically when DynamicPPL is available alongside DistributionsInference.
It builds a Turing model from a fittable distribution with `distribution_to_turing`.
The model samples the estimated rows from their priors and scores the data.

## Public API

The extension's docstrings render here.

```@autodocs
Modules = [Base.get_extension(DistributionsInference, :DistributionsInferenceDynamicPPLExt)]
```

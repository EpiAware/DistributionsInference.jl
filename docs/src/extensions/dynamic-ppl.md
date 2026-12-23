# [DynamicPPL extension](@id extension-dynamic-ppl)

`DistributionsInferenceDynamicPPLExt` is loaded automatically when DynamicPPL is available alongside DistributionsInference.
It builds a Turing model from a fittable distribution with `to_turing`.
The model samples the estimated rows from their priors and scores the data.
`from_inference` and `to_parameters` read the chain that Turing returns.

## Public API

```@autodocs
Modules = [Base.get_extension(DistributionsInference, :DistributionsInferenceDynamicPPLExt)]
```

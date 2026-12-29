# [DynamicPPL extension](@id extension-dynamic-ppl)

`InferenceAdaptersDynamicPPLExt` is loaded automatically when DynamicPPL is available alongside InferenceAdapters.
It builds a Turing model from a fittable distribution with [`to_turing`](@ref InferenceAdapters.to_turing).
The model samples the estimated rows from their priors and scores the data.
Reading the chain back needs FlexiChains too, as [its own page](@ref extension-dynamic-ppl-flexi-chains) says.

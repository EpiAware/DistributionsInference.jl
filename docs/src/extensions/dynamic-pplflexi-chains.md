# [DynamicPPL and FlexiChains extension](@id extension-dynamic-ppl-flexi-chains)

`InferenceAdaptersDynamicPPLFlexiChainsExt` is loaded automatically when DynamicPPL and FlexiChains are available alongside InferenceAdapters.
[`from_inference`](@ref InferenceAdapters.from_inference) and [`to_parameters`](@ref InferenceAdapters.to_parameters) then read the chain that Turing returns for a model from [`to_turing`](@ref InferenceAdapters.to_turing).

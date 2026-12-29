# [FlexiChains extension](@id extension-flexi-chains)

`InferenceAdaptersFlexiChainsExt` is loaded automatically when FlexiChains is available alongside InferenceAdapters.
[`from_inference`](@ref InferenceAdapters.from_inference) and [`to_parameters`](@ref InferenceAdapters.to_parameters) then read a `FlexiChain`, and [`to_chain`](@ref InferenceAdapters.to_chain) makes one from raw draws.
Wren loads FlexiChains itself.
Raw draws are read back without it.

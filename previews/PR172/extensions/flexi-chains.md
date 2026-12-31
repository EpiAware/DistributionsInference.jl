# FlexiChains extension

`InferenceAdaptersFlexiChainsExt` is loaded automatically when FlexiChains is available alongside InferenceAdapters. [`from_inference`](/lib/public#InferenceAdapters.from_inference) and [`to_parameters`](/lib/public#InferenceAdapters.to_parameters) then read a `FlexiChain`, and [`to_chain`](/lib/public#InferenceAdapters.to_chain) makes one from raw draws. Wren loads FlexiChains itself. Raw draws are read back without it.

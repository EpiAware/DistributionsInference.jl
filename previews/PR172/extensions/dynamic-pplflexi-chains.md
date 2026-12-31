# DynamicPPL and FlexiChains extension

`InferenceAdaptersDynamicPPLFlexiChainsExt` is loaded automatically when DynamicPPL and FlexiChains are available alongside InferenceAdapters. [`from_inference`](/lib/public#InferenceAdapters.from_inference) and [`to_parameters`](/lib/public#InferenceAdapters.to_parameters) then read the chain that Turing returns for a model from [`to_turing`](/lib/public#InferenceAdapters.to_turing).

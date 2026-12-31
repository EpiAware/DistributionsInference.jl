# DynamicPPL extension

`InferenceAdaptersDynamicPPLExt` is loaded automatically when DynamicPPL is available alongside InferenceAdapters. It builds a Turing model from a fittable distribution with [`to_turing`](/lib/public#InferenceAdapters.to_turing). The model samples the estimated rows from their priors and scores the data. Reading the chain back needs FlexiChains too, as [its own page](/extensions/dynamic-pplflexi-chains#extension-dynamic-ppl-flexi-chains) says.

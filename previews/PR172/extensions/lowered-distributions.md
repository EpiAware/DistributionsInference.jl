# LoweredDistributions extension

`DistributionsInferenceLoweredDistributionsExt` is loaded automatically when LoweredDistributions is available alongside DistributionsInference. It makes lowered phase-type families fittable through their rates. This covers `ErlangChain`, `Coxian`, `CTMC`, `PhaseType` and `PhaseTypeDist`.

A `PhaseType` that can start in several phases has a weight for each, named `alpha_1`, `alpha_2` and so on. Only their ratios matter: the probability of starting in a phase is its weight over the sum of the weights. [`from_inference`](/lib/public#DistributionsInference.from_inference) gives a law with the probabilities, and `to_parameters` gives the weights as they were sampled.

## Public API

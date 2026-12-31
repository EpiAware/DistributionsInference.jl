# Getting started

The [home page](../index.md) says what the package is for and shows the shortest fit that runs. The tutorials below go further.

## Installation

```julia
using Pkg
Pkg.add("DistributionsInference")
```

Fitting needs a sampler and a chain type as well, and you choose both. This package builds the model or the log-density, and you sample or optimise it with the package's own tools. The tutorials sample with `Wren` and hold the draws in `FlexiChains`. A separate tutorial shows the [`distribution_to_turing`](/lib/public#DistributionsInference.distribution_to_turing) interface for `DynamicPPL` models.

```julia
Pkg.add(["Wren", "ForwardDiff", "FlexiChains"])
```

Two tutorials ask for more. The custom-distribution page finds a maximum-a-posteriori point through `Bijectors` and `Optim`, and the composed-tree page needs `ComposedDistributions`.

```julia
Pkg.add(["Bijectors", "Optim", "ComposedDistributions"])
```

## The route through a fit

Every fit here is the same three steps, whatever the distribution and sampler.

|      Step |                                                                                                                                                                                                                                                             What you write |                                                           What it gives |
| ---------:| --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------:| -----------------------------------------------------------------------:|
|   Declare |                                                                                                                     [`parameter_rows`](/lib/public#DistributionsInference.parameter_rows) and [`reconstruct`](/lib/public#DistributionsInference.reconstruct) on your type |         one row per scalar parameter, and a way back from a flat vector |
|     Score | [`distribution_to_logdensity`](/lib/public#DistributionsInference.distribution_to_logdensity), [`distribution_to_wren`](/lib/public#DistributionsInference.distribution_to_wren), or [`distribution_to_turing`](/lib/public#DistributionsInference.distribution_to_turing) | a `LogDensityProblems` problem, a `Wren` model, or a `DynamicPPL` model |
| Read back |                                                                                                                                                                                [`inference_to_distribution`](/lib/public#DistributionsInference.inference_to_distribution) |                                                 the fitted distribution |

Each verb has a short alias: [`dist_to_logdensity`](/lib/public#DistributionsInference.dist_to_logdensity), [`dist_to_wren`](/lib/public#DistributionsInference.dist_to_wren), [`dist_to_turing`](/lib/public#DistributionsInference.dist_to_turing) and [`inference_to_dist`](/lib/public#DistributionsInference.inference_to_dist). Only the first step is written per type, and a distribution from a package that already implements the protocol skips it. Sampling and optimising are the package's own calls on what the second step returns: `Wren.nuts`, Turing's `sample`, or `Optim.optimize` on the problem from `distribution_to_logdensity(...; unconstrained = true)`. An object that estimates nothing is refused, since there is no parameter to fit; give a parameter a prior with [`with_priors`](/lib/public#DistributionsInference.with_priors) or read [`parameter_rows`](/lib/public#DistributionsInference.parameter_rows) to see which rows are fixed.

## Tutorials
- [Fitting a custom distribution](/tutorials/custom-distribution#custom-distribution) writes the protocol for a hand-rolled type, samples it with a plain Metropolis loop, and finds a maximum-a-posteriori point with `Optim`.

- [Sampling with Wren](/tutorials/wren#wren-sampling) fits the same distribution with `Wren.nuts` and reads the resulting `VNChain` back with the same calls.

- [Sampling with Turing](/tutorials/turing#turing-sampling) builds the corresponding `DynamicPPL` model and conditions or reads `VarName`-keyed chains.

- [Fitting a composed distribution](/tutorials/composed-distributions#composed-distributions) runs `Wren` against a `ComposedDistributions` tree, partial pooling included. Its extension writes the protocol methods.

## Getting help

For usage questions, ask on the [Julia Discourse](https://discourse.julialang.org) (the SciML or usage categories) or the [epinowcast community forum](https://community.epinowcast.org), our home for epidemiological modelling questions. Please use [GitHub issues](https://github.com/EpiAware/DistributionsInference.jl/issues) for bug reports and feature requests only.

The layout, navigation, and infrastructure of this site are generated by [EpiAwarePackageTools](https://epiawarepackagetools.epiaware.org). Its docs cover customising the generated pages and how template sync keeps this repository current.

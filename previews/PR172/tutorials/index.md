# Getting started

The [home page](../index.md) says what the package is for and shows the shortest fit that runs. The tutorials below go further.

## Installation

```julia
using Pkg
Pkg.add("InferenceAdapters")
```

Fitting needs a sampler and a chain type as well, and you choose both. This package builds the model or the log-density, and you sample or optimise it with the package's own tools. The tutorials sample with `Wren`, which returns the draws as a chain from `FlexiChains`. A separate tutorial shows the [`to_turing`](/lib/public#InferenceAdapters.to_turing) interface for `DynamicPPL` models.

```julia
Pkg.add(["Wren", "ForwardDiff", "FlexiChains"])
```

Three tutorials need more packages. The custom-distribution page finds a maximum-a-posteriori point through `Bijectors` and `Optim`, the page on fitting without a sampler adds `Pathfinder` to those, and the composed-tree page needs `ComposedDistributions`.

```julia
Pkg.add(["Bijectors", "Optim", "Pathfinder", "ComposedDistributions"])
```

The figures are drawn with `AlgebraOfGraphics` and `CairoMakie`.

```julia
Pkg.add(["AlgebraOfGraphics", "CairoMakie"])
```

## Steps of a fit

Every fit here is the same three steps, whatever the distribution and sampler.

|      Step |                                                                                                                                                                What you write |                                                           What it gives |
| ---------:| -----------------------------------------------------------------------------------------------------------------------------------------------------------------------------:| -----------------------------------------------------------------------:|
|   Declare |                                                                                                                      [`@uncertain`](/lib/public#InferenceAdapters.@uncertain) |       a model that knows which parameters to estimate, and their priors |
|     Score | [`to_logdensity`](/lib/public#InferenceAdapters.to_logdensity), [`to_wren`](/lib/public#InferenceAdapters.to_wren), or [`to_turing`](/lib/public#InferenceAdapters.to_turing) | a `LogDensityProblems` problem, a `Wren` model, or a `DynamicPPL` model |
| Read back |                                                                                                              [`from_inference`](/lib/public#InferenceAdapters.from_inference) |                                                 the fitted distribution |

A type of your own also needs [`parameter_rows`](/lib/public#InferenceAdapters.parameter_rows) and [`reconstruct_rows`](/lib/public#InferenceAdapters.reconstruct_rows), which list its parameters and build it from their values. Sampling and optimising are the package's own calls on what the second step returns: `Wren.nuts`, Turing's `sample`, or `Optim.optimize` on the problem from `to_logdensity(...; unconstrained = true)`. An object that estimates nothing is refused, since there is no parameter to fit. [`priors`](/lib/public#InferenceAdapters.priors) lists what a model estimates and what it takes as known.

## Tutorials
- [Sampling with Wren](/tutorials/wren#wren-sampling) gives priors to a `Weibull`, samples it with `Wren.nuts`, and turns the draws back into a distribution.

- [Fitting a custom distribution](/tutorials/custom-distribution#custom-distribution) writes the two methods a distribution of your own needs, samples it with Wren, and finds the most likely values with `Optim`.

- [Sampling with Turing](/tutorials/turing#turing-sampling) builds the corresponding `DynamicPPL` model and conditions or reads `VarName`-keyed chains.

- [Fitting a whole model](/tutorials/whole-models#whole-models) writes a model as a function of its arguments, says which are unknown, and reads the fit back by name.

- [Fitting a composed distribution](/tutorials/composed-distributions#composed-distributions) runs `Wren` against a `ComposedDistributions` tree, partial pooling included. Its extension writes the protocol methods.

- [Fitting without a sampler](/tutorials/without-a-sampler#without-a-sampler) gets an approximate answer in under a millisecond, for screening many data sets or checking a model.

## Getting help

For usage questions, ask on the [Julia Discourse](https://discourse.julialang.org) (the SciML or usage categories) or the [epinowcast community forum](https://community.epinowcast.org), our home for epidemiological modelling questions. Please use [GitHub issues](https://github.com/EpiAware/DistributionsInference.jl/issues) for bug reports and feature requests only.

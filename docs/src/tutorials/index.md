# [Getting started](@id getting-started)

The [home page](../index.md) says what the package is for and shows the shortest fit that runs.
The tutorials below go further.

## Installation

```julia
using Pkg
Pkg.add("InferenceAdapters")
```

Fitting needs a sampler and a chain type as well, and you choose both.
This package builds the model or the log-density, and you sample or optimise it with the package's own tools.
The tutorials sample with `Wren`, which returns the draws as a chain from `FlexiChains`.
A separate tutorial shows the [`to_turing`](@ref InferenceAdapters.to_turing) interface for `DynamicPPL` models.

```julia
Pkg.add(["Wren", "ForwardDiff", "FlexiChains"])
```

Three tutorials need more packages.
The custom-distribution page finds a maximum-a-posteriori point through `Bijectors` and `Optim`, the page on fitting without a sampler adds `Pathfinder` to those, and the composed-tree page needs `ComposedDistributions`.

```julia
Pkg.add(["Bijectors", "Optim", "Pathfinder", "ComposedDistributions"])
```

The figures are drawn with `AlgebraOfGraphics` and `CairoMakie`.

```julia
Pkg.add(["AlgebraOfGraphics", "CairoMakie"])
```

## Steps of a fit

Every fit here is the same three steps, whatever the distribution and sampler.

| Step | What you write | What it gives |
|---|---|---|
| Declare | [`parameter_rows`](@ref) and [`reconstruct_rows`](@ref InferenceAdapters.reconstruct_rows) on your type | one row per parameter, and a way back from a flat vector |
| Score | [`to_logdensity`](@ref InferenceAdapters.to_logdensity), [`to_wren`](@ref InferenceAdapters.to_wren), or [`to_turing`](@ref InferenceAdapters.to_turing) | a `LogDensityProblems` problem, a `Wren` model, or a `DynamicPPL` model |
| Read back | [`from_inference`](@ref InferenceAdapters.from_inference) | the fitted distribution |

Only the first step is written per type, and a distribution from a package that already implements the protocol skips it.
Sampling and optimising are the package's own calls on what the second step returns: `Wren.nuts`, Turing's `sample`, or `Optim.optimize` on the problem from `to_logdensity(...; unconstrained = true)`.
An object that estimates nothing is refused, since there is no parameter to fit.
Read [`parameter_rows`](@ref) to see which rows are fixed, and give one a prior in your own method, or with `uncertain` in a composed tree.
[`with_priors`](@ref) changes the prior of a parameter that is already estimated, and a prior of `nothing` holds it at its value.
A parameter left out of `with_priors` keeps its default prior, and one left out of `uncertain` is fixed.

## Tutorials

- [Sampling with Wren](@ref wren-sampling) gives priors to a `Weibull`, samples it with `Wren.nuts`, and turns the draws back into a distribution.
- [Fitting a custom distribution](@ref custom-distribution) writes the two methods a distribution of your own needs, samples it with Wren, and finds the most likely values with `Optim`.
- [Sampling with Turing](@ref turing-sampling) builds the corresponding `DynamicPPL` model and conditions or reads `VarName`-keyed chains.
- [Fitting a composed distribution](@ref composed-distributions) runs `Wren` against a `ComposedDistributions` tree, partial pooling included.
  Its extension writes the protocol methods.

- [Fitting without a sampler](@ref without-a-sampler) gets an approximate answer in under a millisecond, for screening many data sets or checking a model.

## Getting help

For usage questions, ask on the [Julia Discourse](https://discourse.julialang.org)
(the SciML or usage categories) or the [epinowcast community forum](https://community.epinowcast.org),
our home for epidemiological modelling questions.
Please use [GitHub issues](https://github.com/EpiAware/DistributionsInference.jl/issues)
for bug reports and feature requests only.

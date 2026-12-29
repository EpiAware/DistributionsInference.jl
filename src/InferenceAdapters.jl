@doc raw"""
    InferenceAdapters

Fit a delay, a time series or any other EpiAware model with Turing, Wren or an
optimiser, and read the result back as the same kind of model.

A distribution names its own parameters (`parameter_rows`) and rebuilds itself
from a flat vector of them (`reconstruct_rows`). This package turns that
protocol into a `LogDensityProblems` log-density (`to_logdensity`,
with `unconstrained = true` for the unconstrained scale) and reads fitted draws
back onto the distribution (`from_inference`, and
`to_parameters` for the draws themselves). Default priors come from
`default_prior` and `with_priors`.

Extensions add the rest. `Bijectors` provides the unconstrained transform
(`to_constrained`, `to_unconstrained`) and
`to_parameter_distribution`, the joint posterior fitted as an
`MvNormal` on the unconstrained scale. `DynamicPPL` (`to_turing`)
and `Wren` (`to_wren`) return models for their samplers, with a
`VarName`-keyed readback. `ModifiedDistributions`, `CensoredDistributions`,
`ConvolvedDistributions` and `LoweredDistributions` make those types fittable
on their own, not only as a leaf inside a composed tree.

Sampling and optimising are left to each package's own tools.

# Examples
```jldoctest
using InferenceAdapters, Distributions

[row.name for row in parameter_rows(Gamma(2.0, 1.0))]

# output

2-element Vector{Symbol}:
 :alpha
 :theta
```
"""
module InferenceAdapters

using ComposedDistributions: ComposedDistributions
using EpiAwareADTools: primal, truncated_ad_safe
using FillArrays: Fill
using Distributions: Distributions
using DocStringExtensions: @template, DOCSTRING, EXPORTS, IMPORTS,
    TYPEDEF, TYPEDFIELDS, TYPEDSIGNATURES
using LogDensityProblems: LogDensityProblems
using FlexiChains: FlexiChains
using PrecompileTools: @compile_workload, @setup_workload
using Random: Random

include("docstrings.jl")

include("extensions.jl")
include("protocol.jl")
include("validation.jl")
include("engine.jl")
include("priors.jl")
include("distributions.jl")
include("composed.jl")
include("readback.jl")
include("inference.jl")
include("turing.jl")
include("wren.jl")
include("bijectors.jl")
include("show.jl")
include("public.jl")

include("precompile.jl")

end # module InferenceAdapters

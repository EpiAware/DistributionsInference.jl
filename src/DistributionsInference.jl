"""
    DistributionsInference

The inference layer for the EpiAware composable-modelling stack: a
PPL-neutral fit protocol (parameter rows, flat dimension, reconstruct
hook), a `LogDensityProblems`-based log-density engine, and a `FlexiChains`
readback, with no probabilistic programming language in the core package.

The protocol (`parameter_rows`, `reconstruct`), default-prior assembly over it
(`default_prior`, `with_priors`), the engine (`distribution_to_logdensity`,
`logdensity`, `FitLogDensity`) and the dotted-name `FlexiChains` readback
`inference_to_distribution`, `inference_to_distributions`, their
`inference_to_dist`/`inference_to_dists` aliases, and
`inference_to_parameters` for the exact draws themselves) are implemented
here; `FlexiChains` is a hard dependency. Everything else arrives through an
extension: `Wren` (`distribution_to_wren`, both the model-building form and the
`FlexiChain`-returning NUTS sampling form, plus `VarName`-keyed chain readback),
`DynamicPPL` (`distribution_to_turing`, both the model-building form and the
`FlexiChain`-returning sampling form), `DynamicPPL` (the
`VarName`-keyed dispatch of the readback functions above),
`Bijectors` (`to_constrained`, `to_unconstrained`, the
`logdensity_to_objective` / `objective_to_distribution` pair built on them,
and `inference_to_parameter_distribution`, the joint posterior fitted as an
`MvNormal` on the unconstrained scale; `distribution_to_objective` is written
in core over the objective pair, so it needs `Bijectors` loaded the same
way), `AdvancedMH` x `Bijectors`
(`distribution_to_advancedmh`), `ComposedDistributions` (the fit protocol
over a composed tree's own codec), `ModifiedDistributions` (the fit protocol
for a standalone modifier distribution, not only as a leaf inside a composed
tree) and `Optim` (the `minimise` step of `optimise_distribution`).

# Examples
```jldoctest
julia> using DistributionsInference
```
"""
module DistributionsInference

using Distributions: Distributions
using DocStringExtensions: @template, DOCSTRING, EXPORTS, IMPORTS,
    TYPEDEF, TYPEDFIELDS, TYPEDSIGNATURES
using LogDensityProblems: LogDensityProblems
using EpiAwareADTools: EpiAwareADTools
using LogExpFunctions: LogExpFunctions
using FlexiChains: FlexiChains
using Random: Random

include("docstrings.jl")

include("extensions.jl")
include("protocol.jl")
include("engine.jl")
include("priors.jl")
include("distributions.jl")
include("readback.jl")
include("inference.jl")
include("turing.jl")
include("wren.jl")
include("bijectors.jl")
include("optimise.jl")
include("advancedmh.jl")
include("public.jl")

end # module DistributionsInference

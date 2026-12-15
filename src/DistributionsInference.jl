@doc raw"""
    DistributionsInference

The inference layer for the EpiAware composable-modelling stack: a
PPL-neutral fit protocol (parameter rows, flat dimension, reconstruct
hook), a `LogDensityProblems`-based log-density engine, and a `FlexiChains`
readback, with no probabilistic programming language in the core package.

The protocol (`parameter_rows`, `reconstruct`), default-prior assembly over it
(`default_prior`, `with_priors`), the engine (`distribution_to_logdensity`,
`logdensity`, `FitLogDensity`, and with `unconstrained = true` the
`UnconstrainedLogDensity` wrapper) and the dotted-name `FlexiChains` readback
(`inference_to_distribution`, its `inference_to_dist` alias, and
`inference_to_parameters` for the exact draws themselves) are implemented
here; `FlexiChains` is a hard dependency.
The `dist_to_*` names are short aliases of the `distribution_to_*` verbs.
Everything else arrives through an extension:
`Wren` (`distribution_to_wren`, which returns the model for `Wren.nuts`, plus
`VarName`-keyed chain readback), `DynamicPPL` (`distribution_to_turing`, which
returns the model for `sample`, plus the `VarName`-keyed readback),
`Bijectors` (`to_constrained`, `to_unconstrained`, the
`logdensity_to_objective` / `objective_to_distribution` pair built on them,
and `inference_to_parameter_distribution`, the joint posterior fitted as an
`MvNormal` on the unconstrained scale),
`ComposedDistributions` (the fit protocol over a composed tree's own codec),
`ModifiedDistributions` and `CensoredDistributions` (the fit protocol for a
standalone modifier or censored distribution, not only as a leaf inside a
composed tree).
Sampling and optimising are left to each package's own tools.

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
include("validation.jl")
include("engine.jl")
include("priors.jl")
include("distributions.jl")
include("negbin.jl")
include("readback.jl")
include("inference.jl")
include("turing.jl")
include("wren.jl")
include("bijectors.jl")
include("public.jl")

end # module DistributionsInference

@doc raw"""
    DistributionsInference

The inference layer for the EpiAware composable-modelling stack: a
PPL-neutral fit protocol (parameter rows, flat dimension, reconstruct
hook), a `LogDensityProblems`-based log-density engine, and a `FlexiChains`
readback, with no probabilistic programming language in the core package.

The protocol (`parameter_rows`, and `reconstruct`, which this package shares
with `ComposedDistributions`), default-prior assembly over it
(`default_prior`, `with_priors`), the engine (`distribution_to_logdensity`,
`logdensity`, `FitLogDensity`, and with `unconstrained = true` the
`UnconstrainedLogDensity` wrapper) and the dotted-name `FlexiChains` readback
(`inference_to_distribution`, and `inference_to_parameters` for the exact
draws themselves) are implemented here; `FlexiChains` is a hard dependency.
Everything else arrives through an extension:
`Wren` (`distribution_to_wren`, which returns the model for `Wren.nuts`, plus
`VarName`-keyed chain readback), `DynamicPPL` (`distribution_to_turing`, which
returns the model for `sample`, plus the `VarName`-keyed readback),
`Bijectors` (`to_constrained`, `to_unconstrained`, the
`logdensity_to_objective` / `objective_to_distribution` pair built on them,
and `inference_to_parameter_distribution`, the joint posterior fitted as an
`MvNormal` on the unconstrained scale),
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

using ComposedDistributions: ComposedDistributions
using Distributions: Distributions
using DocStringExtensions: @template, DOCSTRING, EXPORTS, IMPORTS,
    TYPEDEF, TYPEDFIELDS, TYPEDSIGNATURES
using LogDensityProblems: LogDensityProblems
using EpiAwareADTools: EpiAwareADTools
using LogExpFunctions: LogExpFunctions
using FlexiChains: FlexiChains
using Random: Random

import ComposedDistributions: flat_dimension, reconstruct

include("docstrings.jl")

include("extensions.jl")
include("protocol.jl")
include("validation.jl")
include("engine.jl")
include("priors.jl")
include("distributions.jl")
include("composed.jl")
include("negbin.jl")
include("readback.jl")
include("inference.jl")
include("turing.jl")
include("wren.jl")
include("bijectors.jl")
include("public.jl")

end # module DistributionsInference

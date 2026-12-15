# A DynamicPPL model over a fittable object's estimated parameters, declared
# here as a stub with its docstring; the model lives in
# `ext/DistributionsInferenceDynamicPPLExt.jl`.

@doc "

A DynamicPPL model over a fittable object's estimated parameters.

`distribution_to_turing(obj, data)` returns a `DynamicPPL`/`Turing` model whose
free parameters are the estimated parameters of `obj`: one `~` site per
[`estimated_rows`](@ref)`(obj)` row, the same flat parameters
[`distribution_to_logdensity`](@ref) exposes.
It returns the model only.
Sample it with `Turing`'s own tools, for example
`sample(distribution_to_turing(obj, data), NUTS(), 1000; chain_type =
FlexiChain{VarName})`.
Pass `chain_type = FlexiChain{VarName}` with `DynamicPPL`'s `VarName` for
[`inference_to_distribution`](@ref) to read the chain back.
`FlexiChains.VNChain` is the chain `Wren.nuts` returns, which `Turing`
cannot build, and `Turing`'s default chain type is not read back.

It is a light wrapper on the [`distribution_to_logdensity`](@ref) codec: each
estimated row is a named `~` site sampled from its own `prior`, and the data
likelihood plus [`extra_logprior`](@ref) are added with
`DynamicPPL.@addlogprob!` from the codec's [`reconstruct`](@ref)`(obj, θ)`
scored by `loglik`.
The model's total log-density equals
[`logdensity`](@ref)`(distribution_to_logdensity(obj, data), x)` at the
corresponding constrained `x` by construction.

The `~` sites are named to match [`inference_to_distribution`](@ref) exactly:
an estimated row's dotted `name` (e.g. `Symbol(\"onset.shape\")`) becomes the
`VarName` `<prefix>.onset.shape`, so the chain `sample` returns reads back
through [`inference_to_distribution`](@ref) and
[`inference_to_parameters`](@ref) unchanged.
That `VarName`-keyed dispatch lives in the
`DistributionsInferenceDynamicPPLReadbackExt` extension;
`distribution_to_turing` itself needs only `DynamicPPL`.

An object that estimates nothing is an `ArgumentError`, as is an estimated row
with no fixed `prior` (`prior === nothing`, scored instead through
[`extra_logprior`](@ref), e.g. a hierarchical population term; see
[`parameter_rows`](@ref)), which has no `~` site to sample it from.
Sample such an object with [`distribution_to_logdensity`](@ref) +
`LogDensityProblemsAD` instead.
An unknown keyword is an `ArgumentError` naming it and the valid set.

A gradient-based sampler (e.g. `NUTS`) evaluates [`reconstruct`](@ref) at a
`ForwardDiff.Dual`-valued flat vector, so each estimated field of `obj`'s type
must be generically typed.
A field concretely typed `Float64` errors under `NUTS`.

`dist_to_turing` is an alias for this function.
This method is available only when `DynamicPPL` is loaded.

# Arguments
- `obj`: the template fittable object, carrying its [`parameter_rows`](@ref).
- `data`: the observed records scored by `loglik`.

# Keyword Arguments
- `prefix`: the outer submodel variable name the sites are namespaced under
  (default `:d`), matching the readback prefix.
- `loglik`: a reducer `(obj, data) -> Real` scoring `data` against the
  reconstructed object (default: sum of `logpdf(obj, record)`), the same
  default [`distribution_to_logdensity`](@ref) uses.

# Examples
```julia
using DistributionsInference, Distributions, DynamicPPL, Turing, Random
using FlexiChains: FlexiChain

struct TuringGammaLeaf{S <: Real}
    shape::S
    scale::Float64
end

function Distributions.logpdf(d::TuringGammaLeaf, y::Real)
    return logpdf(Gamma(d.shape, d.scale), y)
end

function DistributionsInference.parameter_rows(d::TuringGammaLeaf)
    return [(name = :shape, value = d.shape,
            prior = LogNormal(log(2.0), 0.2), support = (0.0, Inf)),
        (name = :scale, value = d.scale, prior = nothing,
            support = (0.0, Inf))]
end

function DistributionsInference.reconstruct(
        d::TuringGammaLeaf, x::AbstractVector
    )
    return TuringGammaLeaf(x[1], d.scale)
end

leaf = TuringGammaLeaf(2.0, 1.0)
data = [1.5, 2.0, 3.2]

Random.seed!(1)
chain = sample(dist_to_turing(leaf, data), NUTS(), 200;
    chain_type = FlexiChain{VarName}, progress = false)
fitted = inference_to_distribution(leaf, chain, mean)
fitted.scale  # the fixed parameter, untouched
```

# See also
- [`distribution_to_logdensity`](@ref): the PPL-neutral log-density this wraps.
- [`inference_to_distribution`](@ref): read a sampled chain back onto `obj`.
- [`parameter_rows`](@ref) / [`reconstruct`](@ref): the fit protocol this reads.
"
function distribution_to_turing end

# The guard for a session without `DynamicPPL`. The docstring stays on the
# function binding above, so it is declared separately; the extension's method
# takes exactly `(obj, data)`, so this trails a `Vararg` to stay strictly less
# specific than it. With the extension loaded it is reached only by a call with
# extra positional arguments, which this verb does not take.
function distribution_to_turing(obj, data, rest...; kwargs...)
    isempty(rest) && return _extension_required(
        :distribution_to_turing, "DynamicPPL",
        "DistributionsInferenceDynamicPPLExt"
    )
    return _model_only(:distribution_to_turing, "`sample(model, sampler, n)`")
end

@doc "

Alias for [`distribution_to_turing`](@ref).

`dist_to_turing` is the same function under a shorter name: the binding is
identical, so every method, keyword and result is the same.

# Arguments
- `args...`: the arguments of [`distribution_to_turing`](@ref), unchanged.

# Keyword Arguments
- `kwargs...`: the keywords of [`distribution_to_turing`](@ref), unchanged.

# Examples
```jldoctest
using DistributionsInference

dist_to_turing === distribution_to_turing

# output

true
```
"
const dist_to_turing = distribution_to_turing

# The `VarName` an estimated row's `~` site carries, given the model `prefix`
# and the row's dotted `name` (e.g. prefix `:d`, name `Symbol("onset.shape")`
# -> `d.onset.shape`). Its method lives in
# `DistributionsInferenceDynamicPPLExt`, but it is declared in the core module
# so the `VarName`-keyed readback in a sibling extension reaches it by
# ordinary dispatch rather than keeping a second copy of the naming contract.
function _row_varname end

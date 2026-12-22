# A DynamicPPL model over a fittable object's estimated parameters, declared
# here as a stub with its docstring; the model lives in
# `ext/DistributionsInferenceDynamicPPLExt.jl`.

@doc "

A DynamicPPL model over a fittable object's estimated parameters.

`to_turing(obj, data)` returns a `DynamicPPL`/`Turing` model whose
free parameters are the estimated parameters of `obj`: one `~` site per
[`estimated_rows`](@ref)`(obj)` row, the same flat parameters
[`to_logdensity`](@ref) exposes.
It returns the model only.
Sample it with `Turing`'s own tools, for example
`sample(to_turing(obj, data), NUTS(), 1000; chain_type =
FlexiChain{VarName})`.
Pass `chain_type = FlexiChain{VarName}` with `DynamicPPL`'s `VarName` for
[`from_inference`](@ref) to read the chain back.

It wraps [`to_logdensity`](@ref): each
estimated row is a named `~` site sampled from its own `prior`, and the data
likelihood plus [`extra_logprior`](@ref) are added with
`DynamicPPL.@addlogprob!` from [`reconstruct_rows`](@ref)`(obj, θ)`
scored by `loglik`.
The model's total log-density equals
[`logdensity`](@ref)`(to_logdensity(obj, data), x)` at the
corresponding constrained `x`.

The `~` sites are named to match [`from_inference`](@ref) exactly:
an estimated row's dotted `name` (e.g. `Symbol(\"onset.shape\")`) becomes the
`VarName` `<prefix>.onset.shape`, so the chain `sample` returns reads back
through [`from_inference`](@ref) and
[`inference_to_parameters`](@ref) unchanged.
That `VarName`-keyed dispatch lives in the
`DistributionsInferenceDynamicPPLReadbackExt` extension;
`to_turing` itself needs only `DynamicPPL`.

An estimated row with no prior of its own (`prior === nothing`, scored through
[`extra_logprior`](@ref)) is a `~` site with a flat density on its `support`.
Drawing such a site from the prior alone gives a start point, not a prior draw.
An object that estimates nothing is an `ArgumentError`.
An unknown keyword is an `ArgumentError` naming it and the valid set.

A gradient-based sampler (e.g. `NUTS`) evaluates [`reconstruct_rows`](@ref) at a
`ForwardDiff.Dual`-valued flat vector, so each estimated field of `obj`'s type
must be generically typed.
A field concretely typed `Float64` errors under `NUTS`.

This method is available only when `DynamicPPL` is loaded.

# Arguments
- `obj`: the template fittable object, carrying its [`parameter_rows`](@ref).
- `data`: the observed records scored by `loglik`.

# Keyword Arguments
- `prefix`: the outer submodel variable name the sites are namespaced under
  (default `:d`), matching the readback prefix.
- `loglik`: a reducer `(obj, data) -> Real` scoring `data` against the
  reconstructed object (default: sum of `logpdf(obj, record)`), the same
  default [`to_logdensity`](@ref) uses.

# Examples
```julia
using DistributionsInference, Distributions, DynamicPPL, Turing, Random
using DistributionsInference: from_inference, to_turing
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

function DistributionsInference.reconstruct_rows(
        d::TuringGammaLeaf, x::AbstractVector
    )
    return TuringGammaLeaf(x[1], d.scale)
end

leaf = TuringGammaLeaf(2.0, 1.0)
data = [1.5, 2.0, 3.2]

Random.seed!(1)
chain = sample(to_turing(leaf, data), NUTS(), 200;
    chain_type = FlexiChain{VarName}, progress = false)
fitted = from_inference(leaf, chain, mean)
fitted.scale  # the fixed parameter, untouched
```

# See also
- [`to_logdensity`](@ref): the PPL-neutral log-density this wraps.
- [`from_inference`](@ref): read a sampled chain back onto `obj`.
- [`parameter_rows`](@ref) / [`reconstruct_rows`](@ref): the fit protocol this
  reads.
"
function to_turing end

# The guard for a session without `DynamicPPL`. The docstring stays on the
# function binding above, so it is declared separately; the extension's method
# takes exactly `(obj, data)`, so this trails a `Vararg` to stay strictly less
# specific than it. With the extension loaded it is reached only by a call with
# extra positional arguments, which this verb does not take.
function to_turing(obj, data, rest...; kwargs...)
    isempty(rest) && return _extension_required(
        :to_turing, "DynamicPPL",
        "DistributionsInferenceDynamicPPLExt"
    )
    return _model_only(:to_turing, "`sample(model, sampler, n)`")
end

# The `VarName` an estimated row's `~` site carries, given the model `prefix`
# and the row's dotted `name` (e.g. prefix `:d`, name `Symbol("onset.shape")`
# -> `d.onset.shape`). Its method lives in
# `DistributionsInferenceDynamicPPLExt`, but it is declared in the core module
# so the `VarName`-keyed readback in a sibling extension reaches it by
# ordinary dispatch.
function _row_varname end

# Default-prior assembly over the fit protocol: a brms-style default prior per
# parameter, and `with_priors` to fill a whole row set. A parameter is one of
# three kinds (a location, a positive scale or shape, or a probability) and
# its default prior follows the kind. The standard `Distributions.jl` families
# know the kind of each of their parameters (`src/distributions.jl`); for any
# other row the kind is read from the row's own name and support below.

# A row's own parameter name, stripping any dotted path prefix
# (`Symbol("onset.shape")` -> `:shape`): the classification below looks at the
# parameter's own natural domain, not the path it sits at.
function _own_param_name(name::Symbol)
    s = string(name)
    i = findlast('.', s)
    return i === nothing ? name : Symbol(s[(i + 1):end])
end

# Location parameters live on the whole line, so they get an unconstrained
# default even under a positive-support row.
function _is_location_param(p::Symbol)
    return p === :mu || p === :location || p === :loc || p === :lower ||
        p === :upper || p === :a || p === :b
end

# Scale/shape/rate-type parameters are positive by construction, so they get
# a positive-truncated default regardless of the row's own `support`.
function _is_positive_param(p::Symbol)
    return p === :sigma || p === :scale || p === :rate || p === :shape ||
        p === :alpha || p === :beta || p === :theta || p === :nu ||
        p === :k || p === :df || p === :mean || p === :sd
end

@doc "

Pick a default prior for one `parameter_rows` row, brms-style.

`default_prior(row)` is [`with_priors`](@ref)'s per-row default for
rows the caller does not override. `row` is a [`parameter_rows`](@ref)-shaped
`NamedTuple` `(; name, value, prior, support)`; the prior family follows the
parameter's own name (the last dotted segment of `name`, e.g. `:shape` from
`Symbol(\"onset.shape\")`), not the row's `support`:

- a `[0, 1]`-support row (a simplex/probability parameter) -> `Uniform(0, 1)`.
- a scale/shape/rate-type name (`:sigma`, `:scale`, `:shape`, `:rate`, ...) ->
  `truncated(Normal(value, scale); lower = 0)`, positive by construction.
- a location name (`:mu`, `:location`, a bound) -> `Normal(value, scale)`,
  unconstrained even under a positive-support row.
- otherwise, falls back to `support`: non-negative ->
  `truncated(Normal(value, scale); lower = 0)`, else `Normal(value, scale)`.

The spread `scale` is `max(abs(value), 1)`, a weakly-informative width that
scales with the parameter's magnitude.

# Arguments
- `row`: a [`parameter_rows`](@ref) row `(; name, value, prior, support)`.

# Examples
```jldoctest
using DistributionsInference, Distributions

row = (name = Symbol(\"onset.shape\"), value = 2.0, prior = nothing,
    support = (0.0, Inf))
DistributionsInference.default_prior(row) ==
    truncated(Normal(2.0, 2.0); lower = 0)

# output

true
```

# See also
- [`with_priors`](@ref): assembles a full row set from this default.
"
function default_prior(row)
    lo, hi = row.support
    own = _own_param_name(row.name)
    kind = if lo == 0 && hi == 1
        :probability
    elseif _is_positive_param(own)
        :positive
    elseif _is_location_param(own)
        :location
    elseif lo >= 0 && isinf(hi)
        :positive
    else
        :location
    end
    return _kind_prior(kind, row.value)
end

# The default prior of a parameter of a given kind, spread by the parameter's
# own magnitude: a weakly informative width `max(abs(value), 1)`.
function _kind_prior(kind::Symbol, value)
    scale = max(abs(float(value)), one(float(value)))
    return if kind === :probability
        Distributions.Uniform(0, 1)
    elseif kind === :positive
        Distributions.truncated(Distributions.Normal(value, scale); lower = 0)
    else
        Distributions.Normal(value, scale)
    end
end

@doc "

A fittable wrapper that overrides some priors of an object.

`with_priors(obj; priors)` returns a `WithPriors`: it carries `obj`'s
[`parameter_rows`](@ref) with the `priors` overrides applied, and its
[`reconstruct`](@ref) is `obj`'s own, so a fitted result is `obj`'s own kind of
object (a `Gamma` stays a `Gamma`). The wrapper is passed to every verb in
place of `obj`: [`distribution_to_logdensity`](@ref),
[`distribution_to_turing`](@ref), [`distribution_to_wren`](@ref),
[`inference_to_distribution`](@ref).

An override keys a row's dotted `name` and replaces that row's prior. It can
only act on a row `obj` already estimates, because `obj`'s `reconstruct` reads
exactly the estimated rows: naming a row `obj` holds fixed (for example the
thinning probability `p` of a `thin` layer, whose `prior` is `nothing`) or a
name `obj` does not have is an `ArgumentError`. A fixed row is estimated by
giving `obj` itself a prior for it, for example with `uncertain` on a composed
tree.

A bare row vector is its own object ([`parameter_rows`](@ref)`(rows) ===
rows`), so `with_priors(rows; priors, default)` returns a row vector of the
same shape with every row's `prior` filled instead: an override for that row's
`name`, else the row's own `prior` if set, else `default(row)` (support-derived,
[`default_prior`](@ref) unless another function is given; `default = nothing`
refuses to invent one).

# Arguments
- `obj`: the fittable object, or a bare row vector.

# Keyword Arguments
- `priors`: per-parameter overrides, an `AbstractDict{Symbol}` keyed by a
  row's dotted `name` (default: empty).
- `default`: row vectors only; a function `row -> prior` for rows not
  overridden and not already carrying a `prior` (default:
  [`default_prior`](@ref)).

# Examples
```jldoctest
using DistributionsInference, Distributions

template = with_priors(
    Gamma(2.0, 2.0); priors = Dict(:alpha => LogNormal(log(2.5), 0.3))
)
fitted = DistributionsInference.reconstruct(template, [3.0, 1.5])
(fitted isa Gamma, fitted.α, fitted.θ)

# output

(true, 3.0, 1.5)
```

# See also
- [`default_prior`](@ref): the support-derived per-row default.
- [`parameter_rows`](@ref): the row inventory read and replaced.
"
function with_priors(obj; priors = Dict{Symbol, Any}(), default = missing)
    ismissing(default) || throw(
        ArgumentError(
            "with_priors(obj; ...) overrides priors only; `default` applies " *
                "to a bare row vector. Valid keywords here: priors"
        )
    )
    rows = collect(parameter_rows(obj))
    names = [row.name for row in rows]
    for key in keys(priors)
        key in names || throw(
            ArgumentError(
                "with_priors: $(repr(key)) is not a parameter of " *
                    "$(typeof(obj)); its parameters are $names"
            )
        )
        row = rows[findfirst(==(key), names)]
        row.prior === nothing && throw(
            ArgumentError(
                "with_priors: $(repr(key)) is fixed by $(typeof(obj)) " *
                    "(its `prior` is `nothing`), and `reconstruct` does not " *
                    "read it, so a prior cannot be attached from outside"
            )
        )
    end
    overridden = map(rows) do row
        if haskey(priors, row.name)
            merge(row, (; prior = priors[row.name]))
        else
            row
        end
    end
    return WithPriors(obj, overridden)
end

function with_priors(
        rows::AbstractVector{<:NamedTuple};
        priors = Dict{Symbol, Any}(), default = default_prior
    )
    return map(rows) do row
        prior = if haskey(priors, row.name)
            priors[row.name]
        elseif row.prior !== nothing
            row.prior
        elseif default !== nothing
            default(row)
        else
            throw(
                ArgumentError(
                    "no prior for $(row.name) and no default supplied"
                )
            )
        end
        return merge(row, (; prior = prior))
    end
end

@doc "

The fittable object [`with_priors`](@ref)`(obj; priors)` returns.

`parameter_rows(w)` is `obj`'s rows with the prior overrides applied;
`reconstruct(w, x)` is `reconstruct(obj, x)`. The object-dependent hooks
([`extra_logprior`](@ref), [`extra_prior_state`](@ref), the data preparation and
the concrete-field guard) forward to `obj`.
"
struct WithPriors{O, R <: AbstractVector{<:NamedTuple}}
    obj::O
    rows::R
end

parameter_rows(w::WithPriors) = w.rows
@doc "

Reconstruct a concrete fittable object from an estimated flat parameter
vector.

`reconstruct(obj, x)` returns a new object of the same kind as `obj` with each
estimated parameter (an [`estimated_rows`](@ref)`(obj)` row, in
[`parameter_rows`](@ref) order) taken from `x`, and every fixed parameter held
at its value in `obj`. `x` is [`flat_dimension`](@ref)`(obj)` long — empty
when `obj` estimates nothing, in which case `reconstruct(obj, x) == obj`.

This is the companion hook every fittable object implements with its own
method, alongside [`parameter_rows`](@ref). The engine's
[`logdensity`](@ref) calls it once per evaluation to score the observations
against the object collapsed at `x`.

An estimated field's type must stay generic (e.g. `shape::S`, not
`shape::Float64`): a gradient-based sampler threads a tracer number (a
`ForwardDiff.Dual`, a `ReverseDiff.TrackedReal`, ...) through `x`, and a
concrete field rejects it with an opaque `MethodError` from inside `obj`'s own
constructor. Both call sites (`logdensity` and the `DynamicPPL` extension's
turing model) guard this ahead of time with a named `ArgumentError` instead.
A `Union`-typed field (e.g. `Union{Float64, Missing}`) is a false negative of
that guard: `isconcretetype` is `false` for a `Union`, so it reads as already
generic even though it cannot hold a tracer either.

# Arguments
- `obj`: the fittable object whose structure is rebuilt.
- `x`: an estimated flat vector of length [`flat_dimension`](@ref)`(obj)`.

# Examples
```jldoctest
using DistributionsInference, Distributions

struct DemoLeaf
    shape::Float64
    scale::Float64
end

function DistributionsInference.parameter_rows(d::DemoLeaf)
    return [(name = :shape, value = d.shape,
            prior = LogNormal(log(2.0), 0.2), support = (0.0, Inf)),
        (name = :scale, value = d.scale, prior = nothing,
            support = (0.0, Inf))]
end

function DistributionsInference.reconstruct(d::DemoLeaf, x::AbstractVector)
    return DemoLeaf(x[1], d.scale)
end

rebuilt = DistributionsInference.reconstruct(DemoLeaf(2.0, 1.0), [3.5])
(rebuilt.shape, rebuilt.scale)

# output

(3.5, 1.0)
```

# See also
- [`parameter_rows`](@ref): the row inventory whose order fixes `x`'s layout.
- [`distribution_to_logdensity`](@ref): the engine assembler built on
  `reconstruct`.
"
function reconstruct(w::WithPriors, x::AbstractVector)
    return reconstruct(w.obj, x)
end
extra_prior_state(w::WithPriors) = extra_prior_state(w.obj)
function extra_logprior(w::WithPriors, reconstructed, x, state)
    return extra_logprior(w.obj, reconstructed, x, state)
end
function _prepare_default_loglik_data(w::WithPriors, data)
    return _prepare_default_loglik_data(w.obj, data)
end
function _concrete_field_candidates(::Type{<:WithPriors{O}}, rows) where {O}
    return _concrete_field_candidates(O, rows)
end

# A distribution with unknown parameters, which goes wherever a delay does: into
# a tree, a convolution or a scaling.

@doc "

A distribution some of whose parameters are unknown, each with a prior.

[`uncertain`](@ref) and [`@uncertain`](@ref) make one from a distribution.
A draw from it draws the unknown parameters first.
It has no density, distribution function, quantile or moment, as those need a
value for every parameter; a fit gives them one.
It prints as it is written with [`@uncertain`](@ref).

# Fields
- `template`: the distribution, with every value that is known. The unknown ones
  have the value that a fit starts from. It is a number where that is all there
  is, as in `uncertain(10.0, law)`.
- `specs`: a `NamedTuple` with the prior of each unknown parameter, in the order
  that `template` has them.
- `places`: how a flat vector fills the template. `nothing` matches the unknown
  values to the parameters of a plain family, and `_ByRows()` to the rows of the
  template. Otherwise it has the value of every row, and where each unknown one
  is among them.
"
struct Uncertain{V <: Distributions.ValueSupport, L, S <: NamedTuple, P} <:
    Distributions.UnivariateDistribution{V}
    template::L
    specs::S
    places::P

    function Uncertain(template::L, specs::S) where {L, S <: NamedTuple}
        isempty(specs) && throw(
            ArgumentError(
                "nothing in $template is unknown; use it as it is"
            )
        )
        places = _places(template, specs)
        return new{_support_kind(L), L, S, typeof(places)}(
            template, specs, places
        )
    end
end
_support_kind(
    ::Type{<:Distributions.Distribution{<:Any, V}}
) where {V} = V
_support_kind(::Type{L}) where {L} =
    eltype(L) <: Integer ? Distributions.Discrete : Distributions.Continuous

@doc "

A prior that nobody chose, which a list of priors marks as a default.

# Fields
- `law`: the prior, which [`prior_law`](@ref) gives.
"
struct DefaultPrior{D}
    law::D
end

@doc "

The prior itself, without the mark of one that nobody chose.

[`uncertain`](@ref) marks the default priors in [`uncertain_specs`](@ref), and
`prior_law(spec)` takes the mark off.
Any other prior is returned as it is.

# Arguments
- `spec`: one of the priors of `uncertain_specs`.

# Examples
```jldoctest
using InferenceAdapters, Distributions
using InferenceAdapters: prior_law, uncertain, uncertain_specs

specs = uncertain_specs(uncertain(Normal(0.0, 1.0)))
println(prior_law(specs.mu))

# output

Normal(0.0, 1.0)
```
"
prior_law(spec) = spec
prior_law(spec::DefaultPrior) = spec.law
Base.show(io::IO, spec::DefaultPrior) = print(io, spec.law)

@doc "

Whether something can be the prior of one unknown number.

It is `true` for a univariate distribution.
A package adds a method for a spec of its own, such as a pool that several
parameters share.

# Arguments
- `x`: what is given as a prior.

# Examples
```jldoctest
using InferenceAdapters, Distributions

InferenceAdapters.is_prior(Normal()), InferenceAdapters.is_prior(1.0)

# output

(true, false)
```
"
is_prior(x) = false
is_prior(::Distributions.UnivariateDistribution) = true
is_prior(::DefaultPrior) = true

@doc "

The priors of the unknown parameters of a distribution, by name.

`uncertain_specs(d)` is a `NamedTuple` for a distribution that
[`uncertain`](@ref) made, also inside a wrapper such as a truncation, and
`nothing` for any other.

# Arguments
- `d`: the distribution.

# Examples
```jldoctest
using InferenceAdapters, Distributions
using InferenceAdapters: @uncertain, uncertain_specs

uncertain_specs(@uncertain Gamma(alpha ~ LogNormal(0.7, 0.2), theta = 1.0))

# output

(alpha = LogNormal(0.7, 0.2),)
```
"
function uncertain_specs(d)
    inner = _inner(d)
    return inner === nothing ? nothing : uncertain_specs(inner)
end
uncertain_specs(d::Uncertain) = d.specs

# --- The fit protocol ---------------------------------------------------------

function _with_specs(rows, specs, field = (;))
    return map(collect(rows)) do row
        spec = get(specs, row.name, nothing)
        spec === nothing && return row
        default = haskey(field, :default) ?
            (; default = spec isa DefaultPrior) : (;)
        return (; row..., prior = prior_law(spec), default...)
    end
end
# A spec that is not a law, such as a pool, has parameters of its own. The
# package that it is from takes the whole distribution over then.
const _LawOrDefault = Union{Distributions.Distribution, DefaultPrior}
_has_only_laws(::Uncertain{<:Any, <:Any, S}) where {S} =
    all(T -> T <: _LawOrDefault, fieldtypes(S))
_taken_over(d) = throw(
    ArgumentError(
        "$d has a prior that is not a distribution, so it needs the package " *
            "which that prior is from"
    )
)

function parameter_rows(d::Uncertain)
    _has_only_laws(d) || return parameter_rows(_taken_over(d))
    return _with_specs(
        [merge(row, (; prior = nothing)) for row in parameter_rows(_base(d))],
        d.specs
    )
end
function estimated_rows(d::Uncertain)
    _has_only_laws(d) || return estimated_rows(_taken_over(d))
    return filter(row -> haskey(d.specs, row.name), parameter_rows(d))
end
_flat_length(d::Uncertain) =
    _has_only_laws(d) ? length(d.specs) : _flat_length(_taken_over(d))
model_priors(d::Uncertain) =
    _has_only_laws(d) ? Symbol[] : model_priors(_taken_over(d))
extra_prior_state(d::Uncertain) =
    _has_only_laws(d) ? nothing : extra_prior_state(_taken_over(d))
extra_logprior(d::Uncertain, law, x, state) = _has_only_laws(d) ?
    zero(float(eltype(x))) : extra_logprior(_taken_over(d), law, x, state)
_kind(d::Uncertain) = _kind(_base(d))
_is_unresolved(::Uncertain) = true
_base(d::Uncertain) =
    d.template isa Real ? _Number(d.template) : d.template

# The estimated values are written over those of the template, as Enzyme cannot
# follow a choice between the two for each one.
function reconstruct_rows(d::Uncertain, x::AbstractVector)
    _has_only_laws(d) || return reconstruct_rows(_taken_over(d), x)
    return _with_values(d, x)
end
function _with_values(d::Uncertain, x)
    length(x) == length(d.specs) || throw(
        DimensionMismatch(
            "$(_kind(d)) has $(length(d.specs)) unknown parameter(s), got " *
                "a flat vector of length $(length(x))"
        )
    )
    return _filled(d, d.places, x)
end
# Says that the values are in the order of the rows of the template, and not of
# its parameters. It is a type because with code coverage on, the compiler does
# not settle a check of `_is_family`, and the type of the law is then not known.
struct _ByRows end
_filled(d, ::Nothing, x) = _filled_by_name(d, _names_and_values(_base(d)), x)
_filled(d, ::_ByRows, x) =
    _filled_by_name(d, _names_and_values_of_rows(_base(d)), x)
function _filled_by_name(d, (names, values), x)
    full = Vector{promote_type(eltype(values), eltype(x))}(values)
    k = 0
    for (i, name) in enumerate(names)
        haskey(d.specs, name) || continue
        k += 1
        full[i] = x[k]
    end
    return reconstruct_rows(_base(d), full)
end
function _filled(d, places, x)
    full = Vector{promote_type(eltype(places.values), eltype(x))}(places.values)
    for (k, i) in enumerate(places.at)
        full[i] = x[k]
    end
    return reconstruct_rows(_base(d), _mark_all(_base(d), full))
end
# What `reconstruct_rows` of a distribution takes, in its order.
function _names_and_values(d)
    inner = _inner(d)
    inner === nothing || return _names_and_values(inner)
    estimable = _estimable(d)
    return (
        _only_estimable(param_names(d), estimable),
        float(collect(_only_estimable(Distributions.params(d), estimable))),
    )
end
function _names_and_values_of_rows(d)
    rows = [estimated_rows(d); _own_rows(d)]
    return [row.name for row in rows], [float(row.value) for row in rows]
end
function _places(template, specs)
    law = _innermost(template)
    law isa Real && return _ByRows()
    _is_family(law) && return nothing
    # The specs of another package, and a type that it fits in its own way.
    all(spec -> spec isa _LawOrDefault, values(specs)) || return _ByRows()
    _says_its_rows(law) || return _ByRows()
    names, values_ = _names_and_values_of_rows(template)
    at = [findfirst(==(name), names) for name in keys(specs)]
    any(isnothing, at) && return _ByRows()
    return (; values = values_, at = sort!(Int[at...]))
end
_innermost(d) = _inner(d) === nothing ? d : _innermost(_inner(d))

# The numbers of a wrapper itself, such as a scale. They are known unless they
# are given a prior, so a fit leaves them out of the flat vector until then, and
# marks a vector that has them after all others.
_own_rows(d) = _inner(d) === nothing ? NamedTuple[] : _own_rows(_inner(d))
struct _WithOwn{T, V <: AbstractVector{T}} <: AbstractVector{T}
    values::V
end
Base.size(x::_WithOwn) = size(x.values)
Base.getindex(x::_WithOwn, i::Int) = x.values[i]
_mark_all(d, x) = _inner(d) === nothing ? x : _mark_all(_inner(d), x)

_only_estimable(::Tuple{}, ::Tuple{}) = ()
_only_estimable(x::Tuple, keep::Tuple{Val{true}, Vararg}) =
    (first(x), _only_estimable(Base.tail(x), Base.tail(keep))...)
_only_estimable(x::Tuple, keep::Tuple{Val{false}, Vararg}) =
    _only_estimable(Base.tail(x), Base.tail(keep))

# --- As a distribution --------------------------------------------------------

Base.eltype(::Type{<:Uncertain{<:Any, L}}) where {L} = eltype(L)
Distributions.params(d::Uncertain) = Distributions.params(d.template)
param_names(d::Uncertain) = param_names(d.template)
param_supports(d::Uncertain) = param_supports(d.template)
Base.minimum(d::Uncertain) = minimum(d.template)
Base.maximum(d::Uncertain) = maximum(d.template)
Distributions.insupport(d::Uncertain, x::Real) =
    Distributions.insupport(d.template, x)
Distributions.sampler(d::Uncertain) = d
Base.rand(rng::Random.AbstractRNG, d::Uncertain) = _draw(
    rng, _with_values(
        d, [rand(rng, prior_law(spec)) for spec in values(d.specs)]
    )
)
_draw(rng, d) = rand(rng, d)
_draw(rng, x::Real) = x
EpiAwareADTools.map_params(g::G, d::Uncertain) where {G} =
    Uncertain(EpiAwareADTools.map_params(g, d.template), d.specs)

@noinline _throw_unknown(d, f) = throw(
    ArgumentError(
        "`$f` needs a value for every parameter, and in $d " *
            "$(join(("`$name`" for name in keys(d.specs)), ", ")) " *
            "$(length(d.specs) == 1 ? "is" : "are") unknown. Fit it, or set " *
            "each with `uncertain(d; $(first(keys(d.specs))) = value)`"
    )
)
for f in (:logpdf, :pdf, :cdf, :logcdf, :ccdf, :logccdf, :quantile)
    @eval Distributions.$f(d::Uncertain, ::Real) =
        _throw_unknown(d, $(QuoteNode(f)))
end
# These would answer from the range of the template alone.
for f in (:logpdf, :pdf, :cdf, :logcdf, :ccdf, :logccdf)
    @eval EpiAwareADTools.$(Symbol(f, :_ad_safe))(d::Uncertain, ::Real) =
        _throw_unknown(d, $(QuoteNode(f)))
end
for f in (:mean, :var, :std)
    @eval Distributions.$f(d::Uncertain) = _throw_unknown(d, $(QuoteNode(f)))
end

# `truncated` and `censored` need a distribution function, so they go inside.
for f in (:truncated, :censored)
    @eval begin
        Distributions.$f(d::Uncertain, lower::T, upper::T) where {T <: Real} =
            Uncertain(Distributions.$f(d.template, lower, upper), d.specs)
        Distributions.$f(d::Uncertain, lower::Real, ::Nothing) =
            Uncertain(Distributions.$f(d.template, lower, nothing), d.specs)
        Distributions.$f(d::Uncertain, ::Nothing, upper::Real) =
            Uncertain(Distributions.$f(d.template, nothing, upper), d.specs)
        Distributions.$f(d::Uncertain, ::Nothing, ::Nothing) = d
    end
end

Base.:(==)(a::Uncertain, b::Uncertain) =
    a.template == b.template && a.specs == b.specs
Base.hash(d::Uncertain, h::UInt) =
    hash(d.specs, hash(d.template, hash(:Uncertain, h)))

# As it is written in `@uncertain`, where the template is a call by name.
function Base.show(io::IO, d::Uncertain)
    d.template isa Real &&
        return print(io, "uncertain($(d.template), $(d.specs.value))")
    if _is_family(d.template)
        print(io, nameof(typeof(d.template)), "(")
        named = zip(param_names(d.template), Distributions.params(d.template))
        texts = map(collect(named)) do (name, value)
            haskey(d.specs, name) ? "$name ~ $(d.specs[name])" :
                "$name = $value"
        end
        return print(io, join(texts, ", "), ")")
    end
    texts = [
        "$(_as_written(_row_path((; name)))) => $spec"
            for (name, spec) in pairs(d.specs)
    ]
    return print(io, "uncertain($(d.template), $(join(texts, ", ")))")
end
Base.show(io::IO, ::MIME"text/plain", d::Uncertain) = show(io, d)

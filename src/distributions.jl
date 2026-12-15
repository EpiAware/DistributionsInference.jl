# The fit protocol for standard `Distributions.jl` families, so a plain
# `Gamma`, `LogNormal`, ... is fittable without hand-written methods.
#
# Parameter names are the family's own field names, Greek letters spelt in
# Latin (`Gamma` is `:alpha`, `:theta`), the same names ComposedDistributions
# reports, so a distribution has one set of names standalone, inside a
# modifier and inside a composed tree. The derivation is shared with the
# ModifiedDistributions extension, which peels a modifier down to a native
# family of any kind (`_distribution_rows`).

# Greek to Latin spelling for field names, so `Gamma`'s `α, θ` read as ASCII
# parameter names.
const _GREEK_TO_LATIN = Dict{Char, String}(
    'α' => "alpha", 'β' => "beta", 'γ' => "gamma", 'δ' => "delta",
    'ε' => "epsilon", 'ζ' => "zeta", 'η' => "eta", 'θ' => "theta",
    'ι' => "iota", 'κ' => "kappa", 'λ' => "lambda", 'μ' => "mu",
    'ν' => "nu", 'ξ' => "xi", 'ο' => "omicron", 'π' => "pi",
    'ρ' => "rho", 'σ' => "sigma", 'ς' => "sigma", 'τ' => "tau",
    'υ' => "upsilon", 'φ' => "phi", 'χ' => "chi", 'ψ' => "psi",
    'ω' => "omega",
    'Α' => "Alpha", 'Β' => "Beta", 'Γ' => "Gamma", 'Δ' => "Delta",
    'Ε' => "Epsilon", 'Ζ' => "Zeta", 'Η' => "Eta", 'Θ' => "Theta",
    'Ι' => "Iota", 'Κ' => "Kappa", 'Λ' => "Lambda", 'Μ' => "Mu",
    'Ν' => "Nu", 'Ξ' => "Xi", 'Ο' => "Omicron", 'Π' => "Pi",
    'Ρ' => "Rho", 'Σ' => "Sigma", 'Τ' => "Tau", 'Υ' => "Upsilon",
    'Φ' => "Phi", 'Χ' => "Chi", 'Ψ' => "Psi", 'Ω' => "Omega"
)

# Spell one field name in Latin letters, at generation time only.
function _transliterate_fieldname(s::Symbol)
    str = String(s)
    isascii(str) && return s
    return Symbol(join(get(_GREEK_TO_LATIN, c, string(c)) for c in str))
end

# The parameter names of a distribution type, matched positionally to
# `Distributions.params`: the first `N` transliterated fieldnames of `D`, where
# `P` is the type of `params(d)`. Falls back to positional `:param_i` names when
# the fields do not line up 1:1 with `params`. A `@generated` method, so the
# tuple of names is a compile-time constant.
@generated function _native_param_names(::Type{D}, ::Type{P}) where {D, P}
    n = fieldcount(P)
    positional = ntuple(i -> Symbol(:param_, i), n)
    fns = fieldnames(D)
    (n == 0 || length(fns) < n) && return :($positional)
    for i in 1:n
        fieldtype(D, i) === fieldtype(P, i) || return :($positional)
    end
    names = ntuple(i -> _transliterate_fieldname(fns[i]), n)
    return length(unique(names)) == n ? :($names) : :($positional)
end

# The admissible domain of each parameter, as a tuple matched to
# `Distributions.params`. The families below have their own; any other
# distribution reports its own support for every parameter.
function _param_supports(d::Distributions.Distribution)
    n = fieldcount(typeof(Distributions.params(d)))
    leaf_support = (Distributions.minimum(d), Distributions.maximum(d))
    return ntuple(_ -> leaf_support, Val(n))
end
_param_supports(::Distributions.Normal) = ((-Inf, Inf), (0.0, Inf))
_param_supports(::Distributions.LogNormal) = ((-Inf, Inf), (0.0, Inf))
_param_supports(::Distributions.Gamma) = ((0.0, Inf), (0.0, Inf))
_param_supports(::Distributions.Weibull) = ((0.0, Inf), (0.0, Inf))
_param_supports(::Distributions.Exponential) = ((0.0, Inf),)
_param_supports(::Distributions.Beta) = ((0.0, Inf), (0.0, Inf))
_param_supports(::Distributions.NegativeBinomial) = ((0.0, Inf), (0.0, 1.0))
_param_supports(::Distributions.Poisson) = ((0.0, Inf),)
_param_supports(::Distributions.Uniform) = ((-Inf, Inf), (-Inf, Inf))

# The kind of each parameter, which sets its default prior (`:location`,
# `:positive` or `:probability`), matched to `Distributions.params`.
_param_kinds(::Distributions.Normal) = (:location, :positive)
_param_kinds(::Distributions.LogNormal) = (:location, :positive)
_param_kinds(::Distributions.Gamma) = (:positive, :positive)
_param_kinds(::Distributions.Weibull) = (:positive, :positive)
_param_kinds(::Distributions.Exponential) = (:positive,)
_param_kinds(::Distributions.Beta) = (:positive, :positive)
_param_kinds(::Distributions.NegativeBinomial) = (:positive, :probability)
_param_kinds(::Distributions.Poisson) = (:positive,)
_param_kinds(::Distributions.Uniform) = (:location, :location)

# The parameter rows of a native distribution as a tuple (so the row types
# are inferred), every row fixed (`prior = nothing`).
function _distribution_rows(d::Distributions.Distribution)
    vals = Distributions.params(d)
    names = _native_param_names(typeof(d), typeof(vals))
    supports = _param_supports(d)
    return ntuple(Val(length(vals))) do i
        (
            name = names[i], value = vals[i], prior = nothing,
            support = supports[i],
        )
    end
end

# The families that carry their own fit protocol.
const _FitFamily = Union{
    Distributions.Normal, Distributions.LogNormal, Distributions.Gamma,
    Distributions.Weibull, Distributions.Exponential, Distributions.Beta,
    Distributions.NegativeBinomial, Distributions.Poisson,
    Distributions.Uniform,
}

@doc "

Parameter rows for a standard `Distributions.jl` family, every parameter
estimated under a default prior.

`parameter_rows(d)` for a `Normal`, `LogNormal`, `Gamma`, `Weibull`,
`Exponential`, `Beta`, `NegativeBinomial`, `Poisson` or `Uniform` returns one
row per scalar parameter, named after the family's own fields with Greek
letters spelt in Latin (`Gamma` is `:alpha` and `:theta`, `Normal` is `:mu` and
`:sigma`, `Exponential` is `:theta`). Each row's `support` is the parameter's
own admissible domain and its `prior` is [`default_prior`](@ref), so a
distribution is fittable as it stands. Use [`with_priors`](@ref) to override a
prior, and [`reconstruct`](@ref) to rebuild the family from a flat vector.

A family not listed here, or a distribution built from others, opts in by
implementing `parameter_rows` and `reconstruct` itself.

# Arguments
- `d`: a distribution of one of the families above.

# Examples
```jldoctest
using DistributionsInference, Distributions

rows = parameter_rows(Gamma(2.0, 1.0))
[row.name for row in rows]

# output

2-element Vector{Symbol}:
 :alpha
 :theta
```

# See also
- [`with_priors`](@ref): override the default priors.
- [`reconstruct`](@ref): rebuild the distribution from a flat vector.
"
function parameter_rows(d::_FitFamily)
    rows = _distribution_rows(d)
    kinds = _param_kinds(d)
    return ntuple(Val(length(rows))) do i
        merge(rows[i], (; prior = _kind_prior(kinds[i], rows[i].value)))
    end
end

function reconstruct(d::_FitFamily, x::AbstractVector)
    n = fieldcount(typeof(Distributions.params(d)))
    length(x) == n || throw(
        DimensionMismatch(
            "$(typeof(d)) has $n estimated parameters, got a flat vector of " *
                "length $(length(x))"
        )
    )
    # Unchecked, so a sampler or optimiser proposal at the support boundary (a
    # parameter underflowed to zero) scores as a non-finite log-density
    # instead of throwing from the constructor.
    return Base.typename(typeof(d)).wrapper(
        ntuple(i -> x[i], Val(n))...; check_args = false
    )
end

# A truncated family delegates to the law it truncates: its rows are the
# untruncated law's rows, and `reconstruct` truncates the rebuilt law to the
# same bounds.
function parameter_rows(d::Distributions.Truncated{<:_FitFamily})
    return parameter_rows(d.untruncated)
end

function reconstruct(
        d::Distributions.Truncated{<:_FitFamily}, x::AbstractVector
    )
    return _truncate(reconstruct(d.untruncated, x), d.lower, d.upper)
end

# `Distributions.truncated` evaluates the boundary log-CDFs through code the AD
# backends cannot all differentiate (the regularised incomplete gamma, for a
# `Gamma`). Where the family is continuous, build the same `Truncated` from the
# AD-safe log-CDF hooks of EpiAwareADTools instead; any other family goes
# through the stock constructor.
function _truncate(d::Distributions.UnivariateDistribution, lower, upper)
    return Distributions.truncated(d; lower = lower, upper = upper)
end

function _truncate(d::_FitFamily, lower, upper)
    Distributions.value_support(typeof(d)) === Distributions.Continuous ||
        return Distributions.truncated(d; lower = lower, upper = upper)
    isnothing(lower) && isnothing(upper) && return d
    # A bound at or beyond the support edge has a log-CDF of exactly `-Inf` or
    # `0` and nothing to differentiate, so it never reaches the CDF.
    at_floor = isnothing(lower) || lower <= Distributions.minimum(d)
    at_ceiling = isnothing(upper) || upper >= Distributions.maximum(d)
    loglcdf = at_floor ? float(-Inf) : EpiAwareADTools.logcdf_ad_safe(d, lower)
    logucdf = if at_ceiling
        zero(loglcdf)
    else
        EpiAwareADTools.logcdf_ad_safe(d, upper)
    end
    logtp = LogExpFunctions.logsubexp(logucdf, loglcdf)
    bound_type(b) = isnothing(b) ? typeof(logtp) : typeof(b)
    T = promote_type(
        typeof(loglcdf), typeof(logucdf), typeof(logtp), bound_type(lower),
        bound_type(upper)
    )
    return Distributions.Truncated(
        d, isnothing(lower) ? nothing : T(lower),
        isnothing(upper) ? nothing : T(upper),
        T(loglcdf), exp(T(loglcdf)), exp(T(logucdf)), exp(T(logtp)), T(logtp)
    )
end

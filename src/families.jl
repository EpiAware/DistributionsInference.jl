# The names and the ranges of the parameters of a law, and how to rebuild it
# from their values.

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

function _in_latin(name::Symbol)
    letters = [get(_GREEK_TO_LATIN, c, string(c)) for c in string(name)]
    return Symbol(join(letters))
end

@doc raw"""

The names of the parameters of a law, in the order of `params`.

They are the first fields of the law, with Greek letters spelt in Latin.
Where the fields do not line up with `params`, the names are `:param_1`,
`:param_2` and so on.
A type of your own can say what its parameters are called:

```julia
InferenceAdapters.param_names(::MyDelay) = (:mean, :sd)
```

A wrapper, such as a truncated law, has the names of what is inside it.

# Arguments
- `d`: the law.

# Examples
```jldoctest
using InferenceAdapters, Distributions

InferenceAdapters.param_names(Gamma(2.0, 1.0))

# output

(:alpha, :theta)
```

# See also
- [`param_supports`](@ref): the ranges of the same parameters.
- [`rebuild_leaf`](@ref): the law with other values for them.
"""
function param_names(d)
    inner = _inner(d)
    inner === nothing || return param_names(inner)
    return _field_names(typeof(d), typeof(Distributions.params(d)))
end
# Its first field is another law, not its shape.
param_names(::Distributions.InverseGamma) = (:alpha, :theta)

@generated function _field_names(::Type{D}, ::Type{P}) where {D, P}
    n = fieldcount(P)
    fields = fieldnames(D)
    lined_up = length(fields) >= n &&
        all(i -> fieldtype(D, i) === fieldtype(P, i), 1:n)
    names = lined_up ? map(_in_latin, fields[1:n]) : ()
    allunique(names) && length(names) == n && return names
    return ntuple(i -> Symbol(:param_, i), n)
end

@doc raw"""

The range of each parameter of a law, in the order of `params`.

`param_supports(d)` returns a tuple with a `(lower, upper)` pair for each
parameter, or `nothing` in the place of a pair that is not known.
The common laws of Distributions have theirs here, and a wrapper has those of
what is inside it.
A type of your own can be fitted as it stands once it has them:

```julia
InferenceAdapters.param_supports(::MyDelay) = ((0.0, Inf), (-Inf, Inf))
```

# Arguments
- `d`: the law.

# Examples
```jldoctest
using InferenceAdapters, Distributions

InferenceAdapters.param_supports(LogNormal(1.5, 0.4))

# output

((-Inf, Inf), (0.0, Inf))
```

# See also
- [`param_names`](@ref): the names of the same parameters.
- [`parameter_rows`](@ref): uses both.
"""
function param_supports(d)
    inner = _inner(d)
    inner === nothing || return param_supports(inner)
    known = _supports_of_leaf(d, nothing)
    known === nothing || return known
    d isa Distributions.UnivariateDistribution || return nothing
    return map(_ -> nothing, Distributions.params(d))
end
# A range given to ComposedDistributions for a leaf of a tree counts here too:
# its extension has a method for `nothing`.
_supports_of_leaf(d, ::Any) = nothing

const _REAL_LINE = (-Inf, Inf)
const _POSITIVE = (0.0, Inf)
const _UNIT = (0.0, 1.0)
for (families, supports) in (
        (
            (
                :Normal, :LogNormal, :LogitNormal, :NormalCanon, :Cauchy,
                :Laplace, :Logistic, :Gumbel, :Levy,
            ),
            (_REAL_LINE, _POSITIVE),
        ),
        (
            (
                :Gamma, :Erlang, :Weibull, :InverseGamma, :InverseGaussian,
                :Frechet, :LogLogistic, :Pareto, :Beta, :BetaPrime,
                :FDist, :Skellam,
            ),
            (_POSITIVE, _POSITIVE),
        ),
        (
            (:Exponential, :Rayleigh, :Chi, :Chisq, :TDist, :Poisson),
            (_POSITIVE,),
        ),
        ((:Geometric, :Bernoulli), (_UNIT,)),
        ((:NegativeBinomial, :Binomial), (_POSITIVE, _UNIT)),
        ((:Uniform,), (_REAL_LINE, _REAL_LINE)),
        (
            (:GeneralizedExtremeValue, :GeneralizedPareto, :SkewNormal),
            (_REAL_LINE, _POSITIVE, _REAL_LINE),
        ),
        ((:Dirac,), (_REAL_LINE,)),
    )
    for T in families
        # An older Distributions has fewer of these.
        isdefined(Distributions, T) || continue
        @eval param_supports(::Distributions.$T) = $supports
    end
end

@doc raw"""

The law of the same type with other values for its parameters.

`rebuild_leaf(d, values)` takes them in the order of
[`param_names`](@ref).
It calls the constructor of the type, without its checks where it can, so that
a sampler at the edge of a range gets a density and not an error.
A type of your own needs a method if its parameters are not what its
constructor takes:

```julia
InferenceAdapters.rebuild_leaf(::ByMoments{D}, values::Tuple) where {D} =
    ByMoments{D}(values...)
```

# Arguments
- `d`: the law, which is not a wrapper of another.
- `values`: a tuple of the new values.

# Examples
```jldoctest
using InferenceAdapters, Distributions

println(InferenceAdapters.rebuild_leaf(Gamma(2.0, 1.0), (3.0, 1.5)))

# output

Gamma{Float64}(α=3.0, θ=1.5)
```

# See also
- [`param_names`](@ref): the names of the values.
"""
function rebuild_leaf(d, values::Tuple)
    law = Base.typename(typeof(d)).wrapper
    # The checks are found by dispatch, as Mooncake forward cannot follow
    # `hasmethod`.
    return _has_checks(law) ? law(values...; check_args = false) :
        law(values...)
end
_has_checks(law) = false
# Some laws have two names.
for T in unique(getfield(Distributions, name) for name in names(Distributions))
    T isa Type && T <: Distributions.Distribution || continue
    any(m -> :check_args in Base.kwarg_decl(m), methods(T)) || continue
    @eval _has_checks(::Type{<:$T}) = true
end

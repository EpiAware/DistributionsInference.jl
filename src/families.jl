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
"""
param_names(d) = _field_names(typeof(d), typeof(Distributions.params(d)))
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
The common laws of Distributions have theirs here.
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

# The law of the same family with other parameters. One at the edge of a range
# must not throw, so the checks of the constructor are left out where it has
# them. This is found by dispatch, as Mooncake forward cannot follow
# `hasmethod`.
function _rebuild_law(d, values::Tuple)
    law = Base.typename(typeof(d)).wrapper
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

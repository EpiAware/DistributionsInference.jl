# A fitted result as one joint law over named parameters, and such a law as the
# prior of the parameters it names.

@doc "

The names of the parameters that a joint law is over.

`parameter_names(law)` returns a vector of `Symbol`s, in the order of the values
of `law`, or `nothing` for a law that has not said.
[`uncertain`](@ref) takes any law with names as the prior of those parameters
together.

# Arguments
- `law`: a multivariate distribution.

# Examples

A fixed law for the two parameters of a `LogNormal`, in place of their priors.

```jldoctest
using InferenceAdapters, Distributions
using InferenceAdapters: parameter_names, priors, uncertain

struct Published <: ContinuousMultivariateDistribution end
Base.length(::Published) = 2
Distributions._logpdf(::Published, x::AbstractVector{<:Real}) =
    logpdf(MvNormal([1.6, 0.5], [0.01 0.0; 0.0 0.01]), x)
InferenceAdapters.parameter_names(::Published) = [:mu, :sigma]

Base.show(io::IO, ::Published) = print(io, \"Published()\")

priors(uncertain(LogNormal(1.6, 0.5), Published()))

# output

(mu, sigma) ~ Published()
```

# See also
- [`to_parameter_distribution`](@ref): makes such a law from a fitted result.
"
parameter_names(law) = nothing

@doc "

A joint law over the parameters of a fitted object, on their own scale.

[`to_parameter_distribution`](@ref) makes one.
It is a normal distribution on the unconstrained scale, brought back to the
range of each parameter.
`rand` gives a vector in range and `logpdf` includes the slope of the change of
scale.
It has no `mean`, as there is no simple formula for one; take it from draws.

# Fields
- `normal`: the normal distribution on the unconstrained scale.
- `scale`: a problem over the same parameters with no priors and no data, which
  holds their names, their ranges and the change of scale.
- `ndraws`: the number of draws it was fitted to.
"
struct ParameterDistribution{D, P <: FitLogDensity} <:
    Distributions.ContinuousMultivariateDistribution
    normal::D
    scale::P
    ndraws::Int
end
parameter_names(law::ParameterDistribution) =
    [row.name for row in law.scale.obj]

# The parameters with a flat density on their range, in place of their priors.
function _scale_of(rows)
    tied = _tied(rows)
    tied === nothing || _throw_no_scale(tied)
    flat = [
        isnothing(row.support) ? row : merge(row, (; prior = nothing))
            for row in rows
    ]
    return _assemble(flat, nothing, _no_loglik, flat, _NoExtraPrior(), false)
end
@noinline _throw_no_scale(row) = throw(
    ArgumentError(
        "`$(row.name)` has a $(nameof(typeof(row.prior))) prior, which can " *
            "tie its values together, so it is not free to vary one by one " *
            "and has no joint law here"
    )
)

Base.length(law::ParameterDistribution) = length(law.normal)
Base.eltype(::Type{<:ParameterDistribution}) = Float64
Distributions.insupport(law::ParameterDistribution, x::AbstractVector) =
    length(x) == length(law) && !_past_the_ends(law, x)
# The end of a range has no image on the unconstrained scale. The density is in
# the Bijectors extension, which a law cannot be made without.
_past_the_ends((; scale)::ParameterDistribution, x) =
    _out_of_range(scale.bounds, x) || _on_an_end(scale.bounds, x)

function Distributions._rand!(
        rng::Random.AbstractRNG, law::ParameterDistribution, x::AbstractVector
    )
    z = rand(rng, law.normal)
    return copyto!(x, first(to_constrained(law.scale, z)))
end

for f in (:mean, :var, :cov, :std)
    @eval Distributions.$f(law::ParameterDistribution) = throw(
        ArgumentError(
            "a fitted joint law has no formula for its `" * $(string(f)) *
                "`; take it from draws, as in `rand(law, 1000)`"
        )
    )
end

# The middle of the normal on the scale of the parameters, to start a fit from.
# It is not the mean.
_middle(law) = nothing
_middle(law::ParameterDistribution) =
    first(to_constrained(law.scale, law.normal.μ))

# A law with the names it covers in one object, and where those parameters are
# in the flat vector of that object. `Whole` is whether it covers all that the
# object estimates. It is then the whole prior, and takes the place of
# `extra_logprior` too.
struct _JointPrior{Whole, L}
    law::L
    names::Vector{Symbol}
    at::Vector{Int}
end
_JointPrior{Whole}(law::L, names, at) where {Whole, L} =
    _JointPrior{Whole, L}(law, names, at)

_joint_logprior(::Tuple{}, x) = false
function _joint_logprior(joint::Tuple, x)
    (; law, at) = first(joint)
    return Distributions.logpdf(law, x[at]) +
        _joint_logprior(Base.tail(joint), x)
end

# Whether something is a joint prior that knows its names.
_is_joint(x) = x isa Distributions.Distribution &&
    parameter_names(x) !== nothing

# What the values of each parameter of a law are, with `missing` for a law that
# is not from a fit, whose author chose the names.
_labels(law) = Iterators.repeated(missing)
_labels(law::ParameterDistribution) = map(_labels_of, law.scale.obj)
_labels_of(row) = get(row, :labels, nothing)
# The rows are in the order of the names of the law.
function _same_labels(rows, law)
    for (row, given) in zip(rows, _labels(law))
        own = _labels_of(row)
        ismissing(given) || isequal(given, own) || throw(
            ArgumentError(
                "the joint prior is not over the same `$(row.name)`. Its " *
                    "values are for $(_listed(given)), and those of the " *
                    "object for $(_listed(own))"
            )
        )
    end
    return nothing
end
_listed(::Nothing) = "values with no labels"
_listed(labels) = join(labels, ", ")

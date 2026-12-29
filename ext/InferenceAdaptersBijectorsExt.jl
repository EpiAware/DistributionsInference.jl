# InferenceAdapters x Bijectors: the unconstrained <-> constrained
# transform. Each estimated row carries its constraint in its own prior, so
# `bijector(prior)` per row gives the flat transform with no domain table.
module InferenceAdaptersBijectorsExt

using InferenceAdapters: InferenceAdapters, FitLogDensity,
    ParameterDistribution, UnconstrainedLogDensity, estimated_rows, template,
    flat_priors, _dimension, _flatten, _group_read, _kind, _past_the_ends,
    _read_slot, _scale_of, _write_slot!, _Limited, _ToFree, _reversed,
    _with_slope
using Bijectors: Bijectors, bijector, inverse, with_logabsdet_jacobian
using Distributions: Distributions, Gamma, MvNormal
using PrecompileTools: @compile_workload, @setup_workload
using LinearAlgebra: isposdef
using LogDensityProblems: LogDensityProblems
using Statistics: mean, cov

# A law changed by the limits of its values. The vector functions are for
# DynamicPPL.
struct _Change{F} <: Bijectors.Bijector
    f::F
end
(b::_Change)(x) = b.f(x)
Bijectors.with_logabsdet_jacobian(b::_Change, x) = _with_slope(b.f, x)
Bijectors.inverse(b::_Change) = _Change(_reversed(b.f))
_in_a_row(d) = _Change(_ToFree(nothing, size(d), (length(d),)))
_to_free(d) = _Change(_ToFree(d.limits, size(d), (length(d),)))
Bijectors.bijector(d::_Limited) = _Change(_ToFree(d.limits, size(d), size(d)))
const VectorBijectors = Bijectors.VectorBijectors
VectorBijectors.to_vec(d::_Limited) = _in_a_row(d)
VectorBijectors.from_vec(d::_Limited) = inverse(_in_a_row(d))
VectorBijectors.to_linked_vec(d::_Limited) = _to_free(d)
VectorBijectors.from_linked_vec(d::_Limited) = inverse(_to_free(d))
VectorBijectors.vec_length(d::_Limited) = length(d)
VectorBijectors.linked_vec_length(d::_Limited) = length(d)

# One row's unconstrained -> constrained step, returning `(x_i, logjac_i)`.
# The bijector is built and consumed here rather than materialised into a
# per-row array: `flat_priors` is abstractly typed whenever a tree mixes
# prior families, and Enzyme's reverse mode cannot build a shadow for such an
# array.
function _row_transform(prior, zi)
    return with_logabsdet_jacobian(inverse(bijector(prior)), zi)
end

# The failure path stays out of line so the hot path carries no string
# building (Enzyme treats the throw's captured values as live).
@noinline function _throw_length_mismatch(kind, n, prob)
    throw(
        DimensionMismatch(
            "$kind vector has length $n but $(template(prob)) has " *
                "$(_dimension(prob)) estimated parameter(s)"
        )
    )
end

# Each row has its own transform, so the log-Jacobian is the sum of the per-row
# terms.
function InferenceAdapters.to_constrained(
        prob::FitLogDensity, z::AbstractVector
    )
    length(z) == _dimension(prob) ||
        _throw_length_mismatch("unconstrained", length(z), prob)
    T = float(eltype(z))
    x = Vector{T}(undef, length(z))
    logjac = foldl(
        (acc, group) -> acc + _group_transform!(x, group, z),
        prob.grouped_priors; init = zero(T)
    )
    return x, logjac
end

# One group of priors of the same concrete type: each row's transform infers
# its type, which a loop over the abstract `flat_priors` vector cannot.
function _group_transform!(x, group, z)
    logjac = _slot_transform!(x, group, 1, z)
    for k in 2:length(group.priors)
        logjac += _slot_transform!(x, group, k, z)
    end
    return logjac
end

function _slot_transform!(x, group, k, z)
    prior = group.priors[k]
    xk, logjac = _row_transform(prior, _group_read(group, k, z))
    size(xk) == size(prior) || _throw_no_flat_transform(prior)
    _write_slot!(x, group.slots[k], xk)
    return logjac
end

@noinline function _throw_no_flat_transform(prior)
    throw(
        ArgumentError(
            "the values of a $(_kind(prior)) are not free to vary " *
                "one by one, so it has no unconstrained form of the same " *
                "size here"
        )
    )
end

# The forward direction: no log-Jacobian, since a caller mapping known
# parameter values onto the sampling scale wants the point, not its density.
function InferenceAdapters.to_unconstrained(
        prob::FitLogDensity, x::AbstractVector
    )
    priors = flat_priors(prob)
    length(x) == _dimension(prob) ||
        _throw_length_mismatch("constrained", length(x), prob)
    z = _flatten(
        map(priors, prob.slots) do prior, slot
            z = bijector(prior)(_read_slot(x, slot, size(prior)))
            size(z) == size(prior) || _throw_no_flat_transform(prior)
            z
        end
    )
    all(isfinite, z) || _throw_no_image(prob, x, z)
    return z
end

function Distributions._logpdf(law::ParameterDistribution, x::AbstractVector)
    _past_the_ends(law, x) && return convert(float(eltype(x)), -Inf)
    z, logjac = _unconstrained_with_logjac(law.scale, x)
    return Distributions.logpdf(law.normal, z) + logjac
end
function _unconstrained_with_logjac(prob::FitLogDensity, x::AbstractVector)
    z = Vector{float(eltype(x))}(undef, length(x))
    logjac = foldl(
        (acc, group) -> acc + _group_image!(z, group, x),
        prob.grouped_priors; init = zero(eltype(z))
    )
    return z, logjac
end
function _group_image!(z, group, x)
    logjac = _slot_image!(z, group, 1, x)
    for k in 2:length(group.priors)
        logjac += _slot_image!(z, group, k, x)
    end
    return logjac
end
function _slot_image!(z, group, k, x)
    zk, logjac = with_logabsdet_jacobian(
        bijector(group.priors[k]), _group_read(group, k, x)
    )
    _write_slot!(z, group.slots[k], zk)
    return logjac
end

# Nothing moves away from an infinite start, so a fit would report the value as
# if it had been fitted.
@noinline function _throw_no_image(prob, x, z)
    rows = estimated_rows(template(prob))
    stuck = [
        "`$(row.name)`" for (row, slot) in zip(rows, prob.slots)
            if !all(isfinite, view(z, slot))
    ]
    throw(
        ArgumentError(
            "$(join(stuck, ", ")) cannot be put on the unconstrained scale: " *
                "the value is at an end of its range, or outside it. Start " *
                "from a value inside the range; got $x"
        )
    )
end

# The `UnconstrainedLogDensity` wrapper carries the same transform: each
# method unwraps to the constrained problem.
function InferenceAdapters.to_constrained(
        prob::UnconstrainedLogDensity, z::AbstractVector
    )
    return InferenceAdapters.to_constrained(prob.prob, z)
end

function InferenceAdapters.to_unconstrained(
        prob::UnconstrainedLogDensity, x::AbstractVector
    )
    return InferenceAdapters.to_unconstrained(prob.prob, x)
end

# `to_parameter_distribution`'s joint Gaussian: reuses
# `to_parameters` for the exact per-row draws — its `NamedTuple`
# preserves `estimated_rows(obj)` row order, the same order `flat_priors`/
# `to_unconstrained` build their per-row transform from, so no re-ordering is
# needed between the two.
#
# The scale of each parameter is that of its range, whatever its prior.
function InferenceAdapters._gaussian(obj, nt::NamedTuple)
    cols = values(nt)
    n = length(first(cols))
    n == 0 && throw(
        ArgumentError(
            "`to_parameter_distribution` needs at least one " *
                "selected draw; the resolved `draws` selection is empty"
        )
    )
    prob = _scale_of(estimated_rows(InferenceAdapters._ready(obj)))
    dim = _dimension(prob)
    # A Gaussian fitted to `n <= dim` draws gives a singular (at best
    # rank-deficient) sample covariance, which `MvNormal` would otherwise
    # reject with a bare `PosDefException` from inside PDMats, naming
    # neither this function nor the cause.
    n > dim || throw(
        ArgumentError(
            "`to_parameter_distribution` needs more selected draws " *
                "than estimated parameters to fit a non-singular " *
                "covariance: got $n draw(s) for $dim parameter(s)"
        )
    )
    z = stack(1:n) do j
        x = _flatten(map(col -> col[j], cols))
        InferenceAdapters.to_unconstrained(prob, x)
    end
    mu = vec(mean(z; dims = 2))
    Sigma = cov(z; dims = 2)
    # Enough draws is necessary but not sufficient: exactly collinear rows
    # (one parameter a deterministic function of another on the
    # unconstrained scale) give a rank-deficient covariance at any draw
    # count, and `MvNormal` then fails inside PDMats' Cholesky with a
    # `PosDefException` naming neither this function nor the cause.
    isposdef(Sigma) || throw(
        ArgumentError(
            "`to_parameter_distribution` could not fit a Gaussian: " *
                "the covariance of the unconstrained draws is not positive " *
                "definite. That happens when two estimated parameters are " *
                "collinear on the unconstrained scale (one a deterministic " *
                "function of another), or when a parameter does not vary " *
                "across the selected draws. Estimated parameters: " *
                "$(collect(keys(nt))); selected draws: $n."
        )
    )
    return ParameterDistribution(MvNormal(mu, Sigma), prob, n)
end

# The unconstrained score of a `Gamma` fit, up to where an optimiser takes over.
# Left out of coverage: it runs at precompile time only.
# COV_EXCL_START
@setup_workload begin
    data = [1.5, 2.0, 3.2]
    delay = InferenceAdapters.uncertain(Gamma(2.0, 1.0))
    @compile_workload begin
        prob = InferenceAdapters.to_logdensity(
            delay, data; unconstrained = true
        )
        z = InferenceAdapters.to_unconstrained(prob)
        LogDensityProblems.logdensity(prob, z)
        InferenceAdapters.from_inference(prob, z)
    end
end
# COV_EXCL_STOP

end # module

# DistributionsInference x Bijectors: the unconstrained <-> constrained
# transform. Each estimated row carries its constraint in its own prior, so
# `bijector(prior)` per row gives the flat transform with no domain table.
module DistributionsInferenceBijectorsExt

using DistributionsInference: DistributionsInference, FitLogDensity,
    UnconstrainedLogDensity, estimated_rows, template, flat_priors, _dimension,
    _flatten, _group_read, _read_slot, _write_slot!,
    _check_keywords, _kind, _parameter_draws, _Problem, _RawDraws
using Bijectors: Bijectors, bijector, inverse, with_logabsdet_jacobian
using Distributions: Gamma, MvNormal
using FlexiChains: FlexiChains
using PrecompileTools: @compile_workload, @setup_workload
using LinearAlgebra: isposdef
using LogDensityProblems: LogDensityProblems
using Random: Random
using Statistics: mean, cov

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
function DistributionsInference.to_constrained(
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
function DistributionsInference.to_unconstrained(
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
function DistributionsInference.to_constrained(
        prob::UnconstrainedLogDensity, z::AbstractVector
    )
    return DistributionsInference.to_constrained(prob.prob, z)
end

function DistributionsInference.to_unconstrained(
        prob::UnconstrainedLogDensity, x::AbstractVector
    )
    return DistributionsInference.to_unconstrained(prob.prob, x)
end

# `to_parameter_distribution`'s joint Gaussian: reuses
# `to_parameters` for the exact per-row draws — its `NamedTuple`
# preserves `estimated_rows(obj)` row order, the same order `flat_priors`/
# `to_unconstrained` build their per-row transform from, so no re-ordering is
# needed between the two.
#
# The problem is built only for its transform, so it is given no data.
function DistributionsInference.to_parameter_distribution(
        obj, chain::FlexiChains.FlexiChain;
        draws = nothing, rng = Random.default_rng(), kwargs...
    )
    _check_keywords(
        :to_parameter_distribution, kwargs, (:draws, :prefix, :rng)
    )
    nt = DistributionsInference.to_parameters(
        obj, chain; draws = draws, rng = rng, kwargs...
    )
    cols = values(nt)
    n = length(first(cols))
    n == 0 && throw(
        ArgumentError(
            "`to_parameter_distribution` needs at least one " *
                "selected draw; the resolved `draws` selection is empty"
        )
    )
    prob = DistributionsInference.to_logdensity(obj, nothing)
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
        DistributionsInference.to_unconstrained(prob, x)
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
    return MvNormal(mu, Sigma)
end

function DistributionsInference.to_parameter_distribution(
        prob::_Problem, draws::_RawDraws; kwargs...
    )
    return DistributionsInference.to_parameter_distribution(
        template(prob), _parameter_draws(prob, draws); kwargs...
    )
end

function DistributionsInference.to_parameter_distribution(
        obj, raw::_RawDraws;
        draws = nothing, nchains::Int = 1, rng = Random.default_rng(), kwargs...
    )
    _check_keywords(
        :to_parameter_distribution, kwargs, (:draws, :nchains, :rng)
    )
    return DistributionsInference.to_parameter_distribution(
        obj,
        DistributionsInference.to_chain(obj, raw; nchains = nchains);
        draws = draws, rng = rng
    )
end

# The unconstrained score of a `Gamma` fit, up to where an optimiser takes over.
# Left out of coverage: it runs at precompile time only.
# COV_EXCL_START
@setup_workload begin
    data = [1.5, 2.0, 3.2]
    @compile_workload begin
        prob = DistributionsInference.to_logdensity(
            Gamma(2.0, 1.0), data; unconstrained = true
        )
        z = DistributionsInference.to_unconstrained(prob)
        LogDensityProblems.logdensity(prob, z)
        DistributionsInference.from_inference(prob, z)
    end
end
# COV_EXCL_STOP

end # module

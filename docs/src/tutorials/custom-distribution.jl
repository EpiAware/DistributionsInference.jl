# # [Fitting a custom distribution](@id custom-distribution)
#
# A distribution written by hand becomes fittable by answering two questions:
# what are its parameters, and how does it rebuild itself from a flat vector.
# Nothing else changes.
#
# This tutorial writes those two methods for a Weibull-backed delay, samples the
# posterior with a plain Metropolis sampler and reads the draws back onto the
# distribution.
# It then swaps the likelihood for a survival one and finds a
# maximum-a-posteriori point with an external optimiser.

using DistributionsInference, Distributions, Random

# ## Declaring the parameters
#
# [`parameter_rows`](@ref) returns one row per parameter, carrying its
# name, current value, prior and support.
# A row with a prior is estimated; a row with `prior = nothing` is held fixed.
# [`reconstruct_rows`](@ref DistributionsInference.reconstruct_rows) is the one place the
# type says how to rebuild itself from the flat vector the engine works over.

struct ToyDelay{T <: Real}
    shape::T
    scale::T
end

function Distributions.logpdf(d::ToyDelay, y::Real)
    return logpdf(Weibull(d.shape, d.scale), y)
end

function DistributionsInference.parameter_rows(d::ToyDelay)
    return [
        (
            name = :shape, value = d.shape,
            prior = LogNormal(log(2.0), 0.2), support = (0.0, Inf),
        ),
        (
            name = :scale, value = d.scale, prior = nothing,
            support = (0.0, Inf),
        ),
    ]
end

function DistributionsInference.reconstruct_rows(d::ToyDelay, x::AbstractVector)
    return ToyDelay(x[1], oftype(x[1], d.scale))
end

delay = ToyDelay(2.0, 2.5)
data = [1.5, 2.0, 3.2, 1.8, 2.6]

parameter_rows(delay)

# The fields are typed `T <: Real` and the fixed `scale` is rebuilt through
# `oftype`, so `reconstruct_rows` returns whatever number type it is handed.
# A gradient-based sampler differentiates through this call and passes a dual
# number rather than a `Float64`; a concretely typed field would reject it.

DistributionsInference.reconstruct_rows(delay, [1 // 2])

# ## Scoring a parameter vector
#
# [`distribution_to_logdensity`](@ref) packages the distribution and the data
# into a log-density over the estimated rows alone, and
# [`flat_dimension`](@ref DistributionsInference.flat_dimension) counts them.

prob = distribution_to_logdensity(delay, data)
DistributionsInference.flat_dimension(delay)

# [`logdensity`](@ref DistributionsInference.logdensity) adds the prior's
# log-density at that value to the data likelihood of the distribution rebuilt
# there.

DistributionsInference.logdensity(prob, [2.0])

# ## Sampling the log-density directly
#
# `prob` implements the `LogDensityProblems` interface, so any consumer of that
# interface can drive it.
# `distribution_to_logdensity(...; unconstrained = true)` gives the same
# problem on the unconstrained scale, with the transform's log-Jacobian
# included, so a random-walk proposal can never land outside `shape`'s
# positive support in the first place, with no hand-written `-Inf` guard.
# It needs `Bijectors`.
# The sampler is yours: a short random-walk Metropolis loop is enough here.

using Bijectors, LogDensityProblems

uprob = distribution_to_logdensity(delay, data; unconstrained = true)

function random_walk(rng, prob, z, niters; stepsize = 0.2)
    lp = LogDensityProblems.logdensity(prob, z)
    draws = Vector{Vector{Float64}}(undef, niters)
    for i in 1:niters
        proposal = z .+ stepsize .* randn(rng, length(z))
        lp_new = LogDensityProblems.logdensity(prob, proposal)
        if log(rand(rng)) < lp_new - lp
            z, lp = proposal, lp_new
        end
        draws[i] = copy(z)
    end
    return draws
end

z_draws = random_walk(
    Random.Xoshiro(1), uprob, DistributionsInference.to_unconstrained(uprob), 3000
)

# The draws are on the unconstrained scale.
# `to_constrained` maps them back, and `draws_to_chain` keys them by the
# estimated rows' dotted names, the naming contract every readback verb here
# uses.

constrained_draws = [first(DistributionsInference.to_constrained(uprob, z)) for z in z_draws[1001:end]]
chain = DistributionsInference.draws_to_chain(delay, constrained_draws)

# A gradient-based sampler such as `Wren.nuts` or `Turing` samples the model
# from [`distribution_to_wren`](@ref) or [`distribution_to_turing`](@ref)
# instead, as the next two tutorials show.

# ## Reading the fit back onto the distribution
#
# [`inference_to_distribution`](@ref) reduces the chain straight back to a
# `ToyDelay`, the reduction (here the posterior mean) positional.

fitted = inference_to_distribution(delay, chain, mean)
fitted.shape

# The fixed row came back at its template value.

fitted.scale

# `each = true` keeps every draw instead of reducing them, for a per-draw
# posterior-predictive summary.

all_fitted = inference_to_distribution(delay, chain; each = true)
quantile([mean(Weibull(d.shape, d.scale)) for d in all_fitted], [0.025, 0.975])

# ## Swapping the likelihood
#
# `loglik` is any reducer `(obj, data) -> Real`.
# Right-censored records, known only to exceed a bound, score through `logccdf`
# rather than `logpdf`.

function survival_loglik(obj, records)
    return sum(y -> logccdf(Weibull(obj.shape, obj.scale), y), records)
end
bounds = [1.0, 1.5, 2.0]
survival_prob = distribution_to_logdensity(
    delay, bounds;
    loglik = survival_loglik
)
DistributionsInference.logdensity(survival_prob, [2.0])

# The parameter inventory, the priors and the readback never see the reducer,
# so everything above works unchanged.

survival_uprob = distribution_to_logdensity(
    delay, bounds; loglik = survival_loglik, unconstrained = true
)
survival_draws = random_walk(
    Random.Xoshiro(1), survival_uprob,
    DistributionsInference.to_unconstrained(survival_uprob), 3000
)
survival_chain = DistributionsInference.draws_to_chain(
    delay,
    [first(DistributionsInference.to_constrained(survival_uprob, z)) for z in survival_draws[1001:end]]
)
inference_to_distribution(delay, survival_chain, mean).shape

# `logccdf` for a `Weibull` differentiates, so
# [Sampling with Wren](@ref wren-sampling) hands this same reducer to
# `Wren.nuts`.
# A reducer that draws random replicates internally to marginalise a latent
# variable is noisy as well as usually non-differentiable, so keep it on a
# gradient-free sampler and raise its replicate count until the posterior
# summary stops moving.

# ## A point estimate instead of a posterior
#
# The unconstrained log-density is an unnormalised target, so an optimiser can
# find its mode directly.
# [`to_unconstrained`](@ref DistributionsInference.to_unconstrained)`(prob)`
# gives the start point from the template's own parameter values, the
# optimiser minimises the negative log-density, and
# [`objective_to_distribution`](@ref) maps the minimiser back onto a
# `ToyDelay`.
# The optimiser is the caller's choice; `Optim` is used here.

using Optim

z0 = DistributionsInference.to_unconstrained(uprob)
result = Optim.optimize(
    z -> -LogDensityProblems.logdensity(uprob, z), z0, LBFGS()
)
map_fit = objective_to_distribution(uprob, Optim.minimizer(result))
map_fit.shape

# [`logdensity_to_objective`](@ref) wraps the same negation as a callable when
# that reads better.

f = logdensity_to_objective(uprob)
f(z0) == -LogDensityProblems.logdensity(uprob, z0)

# That is the maximum-a-posteriori point, because `logdensity` always adds an
# estimated row's own prior.
# Maximum likelihood needs a prior flat enough to leave the likelihood alone.

struct ToyDelayML{T <: Real}
    shape::T
    scale::T
end

function Distributions.logpdf(d::ToyDelayML, y::Real)
    return logpdf(Weibull(d.shape, d.scale), y)
end

function DistributionsInference.parameter_rows(d::ToyDelayML)
    return [
        (
            name = :shape, value = d.shape,
            prior = LogNormal(0.0, 100.0), support = (0.0, Inf),
        ),
        (name = :scale, value = d.scale, prior = nothing, support = (0.0, Inf)),
    ]
end

function DistributionsInference.reconstruct_rows(d::ToyDelayML, x::AbstractVector)
    return ToyDelayML(x[1], oftype(x[1], d.scale))
end

ml_prob = distribution_to_logdensity(
    ToyDelayML(2.0, 1.0), data; unconstrained = true
)
ml_result = Optim.optimize(
    z -> -LogDensityProblems.logdensity(ml_prob, z),
    DistributionsInference.to_unconstrained(ml_prob), LBFGS()
)
objective_to_distribution(ml_prob, Optim.minimizer(ml_result)).shape

# The data pull the shape above the prior mean of 2 either way, and the diffuse
# prior pulls it back less.

# ## A parameter that is an array
#
# A row can hold an array, with one prior over the whole of it.
# Here the weekly log mean of some counts follows a random walk.
# The walk is built from standard normal steps `z` and a step size `sigma`, so
# both are estimated under priors that do not depend on each other.

using LinearAlgebra

struct RandomWalkCounts{S <: Real, V <: AbstractVector}
    sigma::S
    z::V
end

log_mean(d::RandomWalkCounts) = cumsum(d.sigma .* d.z)

function DistributionsInference.parameter_rows(d::RandomWalkCounts)
    n = length(d.z)
    return [
        (
            name = :sigma, value = d.sigma,
            prior = LogNormal(log(0.5), 0.5), support = (0.0, Inf),
        ),
        (
            name = :z, value = d.z, prior = MvNormal(zeros(n), I),
            support = (-Inf, Inf),
        ),
    ]
end

# The flat vector holds the elements of `z` in the places after `sigma`.

function DistributionsInference.reconstruct_rows(
        d::RandomWalkCounts, x::AbstractVector
    )
    return RandomWalkCounts(x[1], x[2:end])
end

# The counts are one series rather than separate records, so the likelihood
# scores them together.

counts = [1, 2, 4, 5, 9, 14, 12, 8]
function count_loglik(d, counts)
    return sum(logpdf.(Poisson.(exp.(log_mean(d))), counts))
end

walk = RandomWalkCounts(0.5, zeros(length(counts)))
walk_prob = distribution_to_logdensity(
    walk, counts; loglik = count_loglik, unconstrained = true
)
walk_result = Optim.optimize(
    logdensity_to_objective(walk_prob),
    DistributionsInference.to_unconstrained(walk_prob), LBFGS()
)
walk_fit = objective_to_distribution(walk_prob, Optim.minimizer(walk_result))
round.(exp.(log_mean(walk_fit)); digits = 1)

# A chain from any of the samplers holds `z` as one parameter whose draws are
# vectors, and [`inference_to_distribution`](@ref) averages it element by
# element.
#
# When each element has its own prior, use `product_distribution` on an array
# of priors.
# The array can have any shape, and the prior must have the same one.

product_distribution([LogNormal(0.0, 0.3), LogNormal(0.2, 0.3)])

# ## Next
#
# - [Sampling with Wren](@ref wren-sampling) fits this same distribution
#   with `Wren.nuts` and reads the chain back with the same calls.
# - [Sampling with Turing](@ref turing-sampling) shows the corresponding
#   `DynamicPPL` model interface (`distribution_to_turing`).
# - [Fitting a composed distribution](@ref composed-distributions) runs both
#   routes against a tree built by `ComposedDistributions`.
#   Its extension writes the protocol methods.
# - [Public API](@ref public-api) lists the rest of the protocol
#   ([`with_priors`](@ref),
#   [`estimated_rows`](@ref DistributionsInference.estimated_rows),
#   [`extra_logprior`](@ref DistributionsInference.extra_logprior)).

# # [Fitting a composed distribution](@id composed-distributions)
#
# A tree built with
# [ComposedDistributions](https://composeddistributions.epiaware.org/dev/) is
# fittable as it stands.
# Loading both packages activates an extension that maps the tree's own
# `composed_to_table` onto this package's row schema, so every verb from
# [Fitting a custom distribution](@ref custom-distribution) works on the tree.
#
# This tutorial fits a two-event pathway with `Wren`, then fits a partially
# pooled tree.

using DistributionsInference, Distributions, Random
using ComposedDistributions
using ComposedDistributions: compose, uncertain, pool, event

tree = compose(
    (
        onset_admit = uncertain(Gamma(2.0, 1.0); alpha = LogNormal(log(2.0), 0.2)),
        admit_death = LogNormal(0.5, 0.4),
    )
)

# ## What the tree declares
#
# [`parameter_rows`](@ref) reports every parameter in the tree, keyed by
# `edge.parameter`.
# The `onset_admit` shape carries the prior attached by `uncertain`, so it is
# estimated; everything else has no prior and stays at its value.

parameter_rows(tree)

# One row of the four carries a prior, so the fit has one parameter.

DistributionsInference.flat_dimension(tree)

# ## Fitting it
#
# A tree simulates the records it scores, so the data here are 200 draws from
# the tree itself, each a named delay per event.
# A fit should land near the shape those draws were generated at, 2.

rng = Xoshiro(1)
tree_data = [rand(rng, tree) for _ in 1:200]
tree_data[1]

# From here the calls are the ones the hand-written distribution used, pointed
# at `tree`.
# [`distribution_to_wren`](@ref) builds the model over a tree, one stochastic
# parameter block across every estimated row, and `Wren.nuts` samples it.
# A tree's own dotted row names come back on the chain with no manual
# construction.

using Wren, ForwardDiff

tree_model = distribution_to_wren(tree, tree_data)
chain = Wren.nuts(
    Random.Xoshiro(1), tree_model, 300, 1;
    adtype = Wren.AutoForwardDiff(), progress = false
)
fitted = inference_to_distribution(tree, chain, mean)

# The fit comes back as a tree, so its nodes are reachable by name.

event(fitted, :onset_admit)

# ## Partial pooling
#
# `pool` ties a parameter across branches through a shared population
# distribution, so three districts share what they know about their delay
# without being forced to agree.

population = uncertain(
    LogNormal(log(2.0), 0.3);
    mu = Normal(log(2.0), 0.2),
    sigma = truncated(Normal(0.0, 0.3); lower = 0.0)
)
pooled = compose(
    (
        north = uncertain(Gamma(2.0, 1.0); alpha = pool(:district, population)),
        east = uncertain(Gamma(2.0, 1.0); alpha = pool(:district, population)),
        south = uncertain(Gamma(2.0, 1.0); alpha = pool(:district, population)),
    )
)

[row.name for row in DistributionsInference.estimated_rows(pooled)]

# A location-scale population is reparameterised non-centred, so what is
# estimated is the population's two hyperparameters and one standard normal
# offset per district.
# The estimation boundary moved and the fitting code is unchanged.

pooled_data = [rand(rng, pooled) for _ in 1:200]
pooled_chain = Wren.nuts(
    Random.Xoshiro(1), distribution_to_wren(pooled, pooled_data), 300, 1;
    adtype = Wren.AutoForwardDiff(), progress = false,
    init = Wren.FromUnconstrainedInterval(-0.1, 0.1),
    initial_stepsize = 0.01
)

# The readback puts the offsets back through the population, so a district's
# shape comes out rather than its offset.

event(inference_to_distribution(pooled, pooled_chain, mean), :north)

# ## The one tree PPL samplers refuse
#
# A centred pool scores its members against the reconstructed population rather
# than against a fixed prior of their own, and neither `Wren` nor `DynamicPPL`
# has a sampling path for that yet.
# `distribution_to_wren` (like `distribution_to_turing`) says so instead of
# mis-scoring the model.

centred_pool() = pool(:region, LogNormal(log(2.0), 0.3); noncentred = false)
centred = compose(
    (
        north = uncertain(Gamma(2.0, 1.0); alpha = centred_pool()),
        south = uncertain(Gamma(2.0, 1.0); alpha = centred_pool()),
    )
)

centred_data = [rand(rng, centred) for _ in 1:200]

try
    distribution_to_wren(centred, centred_data)
catch err
    println(sprint(showerror, err))
end

# The log-density route has no such gap, and a sampler driven by hand reads it
# on the *constrained* scale directly.
# The trade is the hand-written `-Inf` guard a random-walk proposal needs
# there, since nothing stops it stepping `alpha` negative.
# (`unconstrained = true` would need a per-row prior to build its transform,
# which a centred row's `extra_logprior` term does not have.)

centred_prob = distribution_to_logdensity(centred, centred_data)

function constrained_walk(rng, prob, x, niters; stepsize = 0.05)
    lp = DistributionsInference.logdensity(prob, x)
    draws = Vector{Vector{Float64}}(undef, niters)
    for i in 1:niters
        proposal = x .+ stepsize .* randn(rng, length(x))
        lp_new = any(<=(0), proposal) ? -Inf :
            DistributionsInference.logdensity(prob, proposal)
        if log(rand(rng)) < lp_new - lp
            x, lp = proposal, lp_new
        end
        draws[i] = copy(x)
    end
    return draws
end

centred_start = Float64[row.value for row in DistributionsInference.estimated_rows(centred)]
centred_draws = constrained_walk(Xoshiro(1), centred_prob, centred_start, 2000)[1001:end]
centred_chain = DistributionsInference.draws_to_chain(centred, centred_draws)
event(inference_to_distribution(centred, centred_chain, mean), :north)

# ## Next
#
# - ComposedDistributions' [verb map](https://composeddistributions.epiaware.org/dev/explanation/concepts)
#   covers `compose`, `uncertain`, `pool` and `update`, the verbs that built
#   the trees here.
# - [Public API](@ref public-api) lists the protocol this extension implements
#   on a tree's behalf.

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
using DistributionsInference: from_inference, to_wren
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

[row.name for row in DistributionsInference.estimated_rows(tree)]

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
# [`to_wren`](@ref DistributionsInference.to_wren) builds the model over a tree, one stochastic
# parameter block across every estimated row, and `Wren.nuts` samples it.
# A tree's own dotted row names come back on the chain with no manual
# construction.

using Wren, ForwardDiff

tree_model = to_wren(tree, tree_data)
chain = Wren.nuts(
    Random.Xoshiro(1), tree_model, 300, 1;
    adtype = Wren.AutoForwardDiff(), progress = false
)
fitted = from_inference(tree, chain, mean)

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
# The estimated parameters differ and the fitting code is the same.

pooled_data = [rand(rng, pooled) for _ in 1:200]
pooled_chain = Wren.nuts(
    Random.Xoshiro(1), to_wren(pooled, pooled_data), 300, 1;
    adtype = Wren.AutoForwardDiff(), progress = false,
    init = Wren.FromUnconstrainedInterval(-0.1, 0.1),
    initial_stepsize = 0.01
)

# The readback puts the offsets back through the population, so a district's
# shape comes out rather than its offset.

event(from_inference(pooled, pooled_chain, mean), :north)

# ## A centred pool
#
# With `noncentred = false` each district's shape is itself a parameter, scored
# against the population rebuilt from the other parameters.
# Centring suits data that say a lot about each district.
# The fitting code is the same.

centred_pool() = pool(:region, LogNormal(log(2.0), 0.3); noncentred = false)
centred = compose(
    (
        north = uncertain(Gamma(2.0, 1.0); alpha = centred_pool()),
        south = uncertain(Gamma(2.0, 1.0); alpha = centred_pool()),
    )
)

centred_data = [rand(rng, centred) for _ in 1:200]
centred_chain = Wren.nuts(
    Random.Xoshiro(1), to_wren(centred, centred_data), 300, 1;
    adtype = Wren.AutoForwardDiff(), progress = false
)
event(from_inference(centred, centred_chain, mean), :north)

# ## Next
#
# - ComposedDistributions' [verb map](https://composeddistributions.epiaware.org/dev/explanation/concepts)
#   covers `compose`, `uncertain`, `pool` and `update`, the verbs that built
#   the trees here.
# - [Public API](@ref public-api) lists the protocol this extension implements
#   on a tree's behalf.

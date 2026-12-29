# The fit protocol of a composed distribution, which goes through the codec of
# ComposedDistributions, for plain, pooled, `Resolve` and shared-tag trees.

@testmodule Trees begin
    using Distributions, ComposedDistributions
    using ComposedDistributions: compose, composed_to_table, event,
        has_uncertain, no_prior, pool, resolve, sequential, shared, uncertain,
        update

    shape_prior = LogNormal(log(2.0), 0.2)
    free_gamma(alpha = shape_prior) = uncertain(Gamma(2.0, 1.0); alpha)

    # One uncertain parameter, side by side with a fixed law and before one.
    steps = (onset_admit = free_gamma(), admit_death = LogNormal(0.5, 0.4))
    plain_tree = compose(steps)
    chain_tree = sequential(steps)

    # Three members of one non-centred pool: two hyperparameters, three latents.
    district = free_gamma(pool(:district))
    noncentred_tree =
        compose((north = district, east = district, south = district))

    # A fixed population has no hyperparameters, and its members are centred.
    centred_pair(population) = compose(
        (
            north = free_gamma(pool(:region, population)),
            south = free_gamma(pool(:region, population)),
        )
    )
    centred_pop = Beta(2.0, 3.0)
    centred_tree = centred_pair(centred_pop)

    # Two branches with an uncertain split, which is one stick coordinate.
    resolve_tree = update(
        resolve(:death => (Gamma(1.5, 1.0), 0.3), :disch => Gamma(2.0, 1.5)),
        (branch_probs = Dirichlet(ones(2)),)
    )

    # One uncertain leaf used twice, which is one parameter.
    shared_leaf = shared(:rate, free_gamma())
    shared_tree = compose((a = shared_leaf, b = shared_leaf))

    export compose, composed_to_table, event, has_uncertain, no_prior, pool,
        sequential, shared, uncertain
    export free_gamma, plain_tree, chain_tree, noncentred_tree, centred_pair,
        centred_pop, centred_tree, resolve_tree, shared_tree
end

@testitem "the rows of a tree are those of its table" setup = [
    Fits, Trees,
] begin
    rows = parameter_rows(plain_tree)
    table = composed_to_table(plain_tree)
    idx = findall(==(:param), table.role)
    @test names_of(rows) == Symbol.(table.edge[idx], ".", table.param[idx])
    @test values_of(rows) == table.value[idx]
    @test [r.support for r in rows] == table.support[idx]
    @test all(splat(===), zip([r.prior for r in rows], table.prior[idx]))
    @test names_of(estimated_rows(plain_tree)) == [Symbol("onset_admit.alpha")]
end

@testitem "a tree is counted and rebuilt as ComposedDistributions does" setup =
    [Fits, Trees] begin
    using ComposedDistributions: flat_dimension, reconstruct

    for (tree, x) in (
            (plain_tree, [3.0]), (noncentred_tree, fill(0.1, 5)),
            (centred_tree, [0.3, 0.6]), (resolve_tree, [0.2]),
            (shared_tree, [2.5]),
        )
        @test _flat_length(tree) == length(x) == flat_dimension(tree)
        @test length(estimated_rows(tree)) == length(x)
        @test reconstruct_rows(tree, x) == reconstruct(tree, x)
    end
end

@testitem "a centred pool scores its members under the population" setup = [
    Fits, Trees,
] begin
    using Bijectors, DynamicPPL, ForwardDiff, Random, Wren
    using InferenceAdapters: extra_logprior, extra_prior_state

    rows = estimated_rows(centred_tree)
    @test names_of(rows) == Symbol.(["north.alpha", "south.alpha"])
    @test all(r -> r.prior === nothing, rows)
    # The population narrows the range of the shape.
    @test all(r -> r.support == (0.0, 1.0), rows)

    x = [0.3, 0.6]
    pooled(tree) = extra_logprior(
        tree, reconstruct_rows(tree, x), x, extra_prior_state(tree)
    )
    @test pooled(centred_tree) ≈ sum(logpdf.(centred_pop, x))
    # A hyperparameter of the population can be differentiated, though its
    # number type is wider than that of `x`.
    @test ForwardDiff.derivative(a -> pooled(centred_pair(Beta(a, 3.0))), 2.0) ≈
        ForwardDiff.derivative(a -> sum(logpdf.(Beta(a, 3.0), x)), 2.0)
    # A tree with no centred pool has nothing to add.
    @test isempty(extra_prior_state(plain_tree))
    @test extra_logprior(
        plain_tree, reconstruct_rows(plain_tree, [2.0]), [2.0],
        extra_prior_state(plain_tree)
    ) == 0.0

    # Every route scores it, also through `with_priors`, which leaves what is
    # estimated alone.
    data = [[0.4, 0.7], [0.6, 0.5]]
    prob = to_logdensity(centred_tree, data)
    expected = logdensity(prob, x)
    wrapped = with_priors(centred_tree)
    @test estimated_rows(wrapped) == rows
    values = Wren.@vnt begin
        θ.north.alpha := x[1]
        θ.south.alpha := x[2]
    end
    for obj in (centred_tree, wrapped)
        @test logdensity(to_logdensity(obj, data), x) ≈ expected
        @test Wren.logjoint(to_wren(obj, data), values) ≈ expected
        turing = DynamicPPL.LogDensityFunction(to_turing(obj, data))
        @test LogDensityProblems.logdensity(turing, x) ≈ expected
    end

    # The extra prior still sees a member that is held at its value.
    member = findfirst(row -> row.prior === nothing, rows)
    held = with_priors(
        centred_tree, rows[member].name => nothing
    )
    at = copy(x)
    at[member] = rows[member].value
    @test logdensity(to_logdensity(held, data), deleteat!(copy(x), member)) ≈
        logdensity(prob, at)

    # The transform is the logit on the range of the population.
    back, logjac = to_constrained(prob, to_unconstrained(prob, x))
    @test back ≈ x
    @test logjac ≈ sum(@. log(x * (1 - x)))
end

@testitem "records with a field for each step are converted once" setup = [
    Fits, Trees,
] begin
    using ComposedDistributions: named_value_vector

    data = [
        (onset_admit = 1.5, admit_death = missing),
        (onset_admit = 2.0, admit_death = 3.0),
    ]
    prob = to_logdensity(plain_tree, data)
    @test prob.data === data
    @test prob.scored_data isa Vector{Vector{Union{Missing, Float64}}}
    @test isequal(
        prob.scored_data, named_value_vector.(Ref(plain_tree), data)
    )
    fitted = reconstruct_rows(plain_tree, [2.5])
    @test logdensity(prob, [2.5]) ≈
        logpdf(shape_prior, 2.5) + sum(r -> logpdf(fitted, r), data)

end

@testitem "the log density of a tree keeps its reference values" setup = [
    Fits, Trees,
] begin
    # Computed with `to_logdensity` of ComposedDistributions 0.1.1.
    for (tree, data, x, expected) in (
            (plain_tree, [[0.5, 2.0], [1.0, 3.0]], [1.5], -5.387924930600233),
            (plain_tree, [[0.5, 2.0], [1.0, 3.0]], [2.0], -5.22923288347558),
            (plain_tree, [[0.5, 2.0], [1.0, 3.0]], [3.2], -11.063115427505103),
            (
                noncentred_tree,
                [[0.5, 2.0, 1.2], [1.0, 3.0, 0.8], [0.9, 1.8, 1.1]],
                [0.1, 0.2, -0.3, 0.4, 0.5], -15.433629679593508,
            ),
            (
                centred_tree, [[0.4, 0.7], [0.6, 0.5]], [0.3, 0.6],
                -3.0600698871687486,
            ),
        )
        @test logdensity(to_logdensity(tree, data), x) ≈ expected rtol =
            1.0e-10
    end
end

@testitem "a chain of a pooled tree reads back by name" setup = [
    Fits, Trees,
] begin
    using ComposedDistributions: reconstruct

    # A different value for each parameter, so a swapped name shows.
    draws = [[0.05 * i + 0.01 * j for j in 1:5] for i in 1:20]
    chain = to_chain(noncentred_tree, draws)
    for (i, name) in enumerate(names_of(estimated_rows(noncentred_tree)))
        @test vec(chain[name]) == getindex.(draws, i)
    end
    @test from_inference(noncentred_tree, chain, mean) ==
        reconstruct(noncentred_tree, mean(draws))
    each = from_inference(noncentred_tree, chain; each = true)
    @test each == reconstruct.(Ref(noncentred_tree), draws)
end

@testitem "a sampled chain reads back onto each kind of tree" setup = [
    Fits, Trees,
] begin
    using ForwardDiff, Random, Wren

    function fit(tree, data; kwargs...)
        chain = Wren.nuts(
            Xoshiro(1), to_wren(tree, data), 200, 1;
            adtype = Wren.AutoForwardDiff(), progress = false, kwargs...
        )
        fitted = from_inference(tree, chain, mean)
        @test !has_uncertain(fitted)
        return fitted
    end

    fit(with_priors(centred_tree), [[0.4, 0.7], [0.6, 0.5]])
    # A tie is sampled once and read back onto both leaves.
    tied = fit(shared_tree, [[0.5, 0.6], [1.0, 0.9], [0.8, 0.7]])
    @test event(tied, :a) == event(tied, :b)
    split = fit(resolve_tree, [0.8, 1.5, 2.2, 0.6])
    @test sum(values(probs(split))) ≈ 1.0
    # A small first step keeps a scale in the funnel from rounding to zero.
    pooled = fit(
        noncentred_tree, [[0.5, 2.0, 1.2], [1.0, 3.0, 0.8], [0.9, 1.8, 1.1]];
        init = Wren.FromUnconstrainedInterval(-0.1, 0.1),
        initial_stepsize = 0.01
    )
    @test all(e -> event(pooled, e) isa Gamma, (:north, :east, :south))
end

@testitem "uncertain trees and leaves, whole or truncated, are scored" setup =
    [Fits, Trees] begin
    using ComposedDistributions: ComposedDistributions, TruncatedTree, compete,
        from_event
    using Random

    function scored_by_hand(d, data, x)
        rows, fitted = estimated_rows(d), reconstruct_rows(d, x)
        expected = sum(logpdf(r.prior, v) for (r, v) in zip(rows, x)) +
            sum(y -> logpdf(fitted, y), data)
        @test isfinite(expected)
        @test logdensity(to_logdensity(d, data), x) ≈ expected
        return fitted
    end

    # No priors given, so each row takes the default one.
    plain = sequential(:a => Gamma(2.0, 1.0), :b => LogNormal(0.5, 0.5))
    tree = uncertain(plain)
    @test names_of(estimated_rows(tree)) ==
        Symbol.(["a.alpha", "a.theta", "b.mu", "b.sigma"])
    data = [rand(Xoshiro(i), plain) for i in 1:50]
    @test scored_by_hand(tree, data, [2.0, 1.0, 0.5, 0.5]) isa
        ComposedDistributions.Sequential

    # Truncated on one event.
    tree = truncated(
        sequential(
            :infection_onset => free_gamma(),
            :onset_admit => LogNormal(0.5, 0.4)
        ); on = :admit
    )
    @test names_of(estimated_rows(tree)) == [Symbol("infection_onset.alpha")]
    data = [
        (infection = 0.0, onset = 3.0, admit = 4.5, obs_time = 12.0),
        (infection = 0.0, onset = 2.5, admit = 3.5, obs_time = 10.0),
    ]
    @test scored_by_hand(tree, data, [2.2]) isa TruncatedTree{:admit}

    # A leaf with no tree around it.
    bare = uncertain(
        Gamma(2.0, 1.5); alpha = shape_prior, theta = LogNormal(log(1.5), 0.2)
    )
    for rows in (parameter_rows(bare), estimated_rows(bare))
        @test names_of(rows) == [:alpha, :theta]
    end
    data = rand(Xoshiro(1), Gamma(3.0, 1.0), 50)
    @test scored_by_hand(bare, data, [2.5, 1.0]) == Gamma(2.5, 1.0)

    # Records named by event, with a branch that starts at an earlier event.
    onset = uncertain(LogNormal(1.5, 0.5); mu = Normal(1.5, 0.5))
    isolation = compete(
        :self => from_event(:onset, Exponential(2.0)),
        :traced => Gamma(4.0, 2.0)
    )
    tree = compose((infection_onset = onset, isolation = isolation))
    data = [
        (infection = 0.0, onset = 4.0, self = 5.0, traced = missing),
        (infection = 0.0, onset = 3.0, self = 4.5, traced = missing),
    ]
    scored_by_hand(tree, data, [1.4])
end

@testitem "a centred pool fits a location below zero" setup = [
    Fits, Trees, OptimFit,
] begin
    using Random

    # The delay is positive but its location parameter is not.
    mu = pool(:site, Normal(-0.5, 0.3); noncentred = false)
    leaf = uncertain(LogNormal(-0.4, 0.4); mu)
    truth, rng = [-0.9, -0.2], Xoshiro(1)
    data = [rand.(rng, LogNormal.(truth, 0.4)) for _ in 1:2000]
    fitted = optim_fit(compose((north = leaf, south = leaf)), data)
    @test [leaf.μ for leaf in fitted.components] ≈ truth atol = 0.05
end

@testitem "every parameter keeps its value through the transform" setup = [
    Fits, Trees,
] begin
    using Bijectors
    using ComposedDistributions: param_names, param_supports

    leaves = [
        Normal(0.5, 1.0), LogNormal(0.5, 1.0), LogitNormal(0.5, 1.0),
        Cauchy(0.5, 1.0), Laplace(0.5, 1.0), Logistic(0.5, 1.0),
        Gumbel(0.5, 1.0), Gamma(2.0, 1.0), Weibull(2.0, 1.0),
        InverseGaussian(2.0, 1.0),
        Frechet(2.0, 1.0), Pareto(2.0, 1.0), Beta(2.0, 1.0),
        Exponential(2.0), Rayleigh(2.0), Chisq(2.0), TDist(2.0), Poisson(2.0),
        Geometric(0.5), NegativeBinomial(2.0, 0.5), Uniform(0.5, 1.0),
        GeneralizedExtremeValue(0.5, 1.0, 0.1),
        GeneralizedPareto(0.5, 1.0, 0.1), SkewNormal(0.5, 1.0, 0.1),
    ]
    # A centred pool has no prior of its own, so its transform comes from the
    # range alone. The population allows every value.
    centred = pool(:g, Normal(0.0, 10.0); noncentred = false)
    for leaf in leaves
        for (name, range) in zip(param_names(leaf), param_supports(leaf))
            tree = compose((x = uncertain(leaf; name => centred),))
            prob = to_logdensity(tree, [[1.0]]; unconstrained = true)
            for value in (-2.5, -0.5, 0.25, 0.75, 3.0)
                range[1] < value < range[2] || continue
                z = to_unconstrained(prob, [value])
                @test only(first(to_constrained(prob, z))) ≈ value
            end
            for z in (-2.0, 0.0, 2.0)
                value = only(first(to_constrained(prob, [z])))
                @test range[1] < value < range[2]
                @test only(to_unconstrained(prob, [value])) ≈ z atol = 1.0e-10
            end
        end
    end
end

@testitem "a parameter with no known range is refused" setup = [
    Fits, Trees,
] begin
    # A family ComposedDistributions has no ranges for.
    struct RangelessDelay{T <: Real} <: ContinuousUnivariateDistribution
        shape::T
    end
    Distributions.params(d::RangelessDelay) = (d.shape,)
    Distributions.logpdf(d::RangelessDelay, x::Real) = logpdf(Gamma(d.shape), x)
    Distributions.minimum(::RangelessDelay) = 0.0
    Distributions.maximum(::RangelessDelay) = Inf

    tree(shape) = compose((x = uncertain(RangelessDelay(2.0); shape),))
    member(population) = tree(pool(:g, population; noncentred = false))
    # The bounds of a fixed population are enough.
    @test only(estimated_rows(member(Gamma(2.0, 1.0)))).support == (0.0, Inf)
    # They are not when they can move with a hyperparameter.
    unknown = "`x.shape` is not known"
    @test_throws unknown to_logdensity(member(free_gamma()), [[1.0]])
    # No default prior can be chosen either.
    @test_throws unknown parameter_rows(tree(no_prior()))
end

@testitem "a range given for a leaf of a tree counts on its own" setup = [
    Fits, Trees,
] begin
    using ComposedDistributions: ComposedDistributions

    struct TreeDelay{T <: Real} <: ContinuousUnivariateDistribution
        shape::T
        scale::T
    end
    Distributions.params(d::TreeDelay) = (d.shape, d.scale)
    Distributions.logpdf(d::TreeDelay, x::Real) =
        logpdf(Gamma(d.shape, d.scale), x)
    @test_throws "param_supports" parameter_rows(TreeDelay(2.0, 1.0))

    ComposedDistributions.param_supports(::TreeDelay) =
        ((0.0, Inf), (0.0, Inf))
    d = TreeDelay(2.0, 1.0)
    @test names_of(parameter_rows(d)) == [:shape, :scale]
    @test reconstruct_rows(d, [3.0, 0.5]) == TreeDelay(3.0, 0.5)
    # Not for a wrapper, as the law rebuilt would lose it.
    @test_throws "parameter_rows" parameter_rows(censored(d; upper = 5.0))
end

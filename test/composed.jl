# DistributionsInference × ComposedDistributions (DI#5): `parameter_rows`,
# `estimated_rows`, `reconstruct_rows` and `extra_logprior`
# for a composed distribution over CD's public codec, checked against CD's own
# equivalents across plain, pooled, `Resolve`-Dirichlet and shared-tag trees.
# `logdensity` is checked against reference values baked in from CD 0.1.1's
# own `to_logdensity`/`logdensity`, since CD 0.2 removes both
# (CD#324).

@testsnippet ComposedFixture begin
    using DistributionsInference, Distributions, ComposedDistributions
    using ComposedDistributions: compose, uncertain, pool, resolve, shared,
        update, composed_to_table

    # A plain two-leaf tree, one leaf uncertain (alpha), one fully fixed.
    plain_tree = compose(
        (
            onset_admit = uncertain(
                Gamma(2.0, 1.0); alpha = LogNormal(log(2.0), 0.2)
            ),
            admit_death = LogNormal(0.5, 0.4),
        )
    )

    # Non-centred pooling: three districts sharing a default LogNormal
    # population, so 2 hyperparameters + 3 latents = 5 estimated.
    noncentred_tree = compose(
        (
            north = uncertain(Gamma(2.0, 1.0); alpha = pool(:district)),
            east = uncertain(Gamma(2.0, 1.0); alpha = pool(:district)),
            south = uncertain(Gamma(2.0, 1.0); alpha = pool(:district)),
        )
    )

    # Centred pooling: a fixed Beta population, so no hyperparameter rows,
    # only the two members' own centred latents.
    centred_pop = Beta(2.0, 3.0)
    centred_tree = compose(
        (
            north = uncertain(
                Gamma(2.0, 1.0); alpha = pool(:region, centred_pop)
            ),
            south = uncertain(
                Gamma(2.0, 1.0); alpha = pool(:region, centred_pop)
            ),
        )
    )

    # A Resolve node with an uncertain (Dirichlet) simplex: the codec
    # estimates the K-1 stick-breaking coordinates, not the probabilities
    # directly.
    fixed_resolve = resolve(
        :death => (Gamma(1.5, 1.0), 0.3),
        :disch => Gamma(2.0, 1.5)
    )
    resolve_tree = update(fixed_resolve, (branch_probs = Dirichlet(ones(2)),))

    # A shared tag tied across two branches: one uncertain parameter,
    # inventoried and estimated once under the tag edge.
    shared_leaf = shared(
        :rate, uncertain(
            Gamma(2.0, 1.0);
            alpha = LogNormal(log(2.0), 0.2)
        )
    )
    shared_tree = compose((a = shared_leaf, b = shared_leaf))
end

@testitem "parameter_rows: dotted edge.param names, prior passed through" setup = [ComposedFixture] begin
    rows = DistributionsInference.parameter_rows(plain_tree)
    tbl = composed_to_table(plain_tree)
    idx = findall(==(:param), tbl.role)
    @test length(rows) == length(idx)
    for (row, i) in zip(rows, idx)
        @test row.name == Symbol(tbl.edge[i], ".", tbl.param[i])
        @test row.value == tbl.value[i]
        @test row.support == tbl.support[i]
        @test row.prior === tbl.prior[i]
    end
    est = DistributionsInference.estimated_rows(plain_tree)
    @test length(est) == 1
    @test only(est).name == Symbol("onset_admit.alpha")
end

@testitem "estimated_rows agree with CD across tree shapes" setup = [ComposedFixture] begin
    for tree in (
            plain_tree, noncentred_tree, centred_tree, resolve_tree,
            shared_tree,
        )
        n = ComposedDistributions.flat_dimension(tree)
        @test DistributionsInference._flat_length(tree) == n
        @test length(DistributionsInference.estimated_rows(tree)) == n
    end
    @test DistributionsInference._flat_length(noncentred_tree) == 5
    @test DistributionsInference._flat_length(centred_tree) == 2
    # A K=2 Dirichlet Resolve estimates one stick coordinate.
    @test DistributionsInference._flat_length(resolve_tree) == 1
    # A shared tag is inventoried once, not once per occurrence.
    @test DistributionsInference._flat_length(shared_tree) == 1
end

@testitem "estimated_rows: a centred-pooled row's DI prior is nothing" setup = [
    ComposedFixture,
] begin
    est = DistributionsInference.estimated_rows(centred_tree)
    @test length(est) == 2
    @test all(row -> row.prior === nothing, est)
    # The Beta population narrows the Gamma shape's own domain, `(0, Inf)`.
    @test all(row -> row.support == (0.0, 1.0), est)
    @test Set(row.name for row in est) ==
        Set(Symbol.(["north.alpha", "south.alpha"]))
end

@testitem "with_priors keeps the parameters of a centred pool" setup = [ComposedFixture] begin
    template = with_priors(centred_tree)
    @test DistributionsInference.estimated_rows(template) ==
        DistributionsInference.estimated_rows(centred_tree)

    data = [[0.4, 0.7], [0.6, 0.5]]
    x = [0.3, 0.6]
    score(obj) = DistributionsInference.logdensity(
        DistributionsInference.to_logdensity(obj, data), x
    )
    @test score(template) ≈ score(centred_tree)
end

@testitem "reconstruct_rows matches ComposedDistributions.reconstruct exactly" setup = [ComposedFixture] begin
    for (tree, x) in (
            (plain_tree, [3.0]), (noncentred_tree, fill(0.1, 5)),
            (centred_tree, [0.3, 0.6]), (resolve_tree, [0.2]), (
                shared_tree, [2.5],
            ),
        )
        @test DistributionsInference.reconstruct_rows(tree, x) ==
            ComposedDistributions.reconstruct(tree, x)
    end
end

@testitem "step-keyed records are converted once, other records stay as given" setup = [
    ComposedFixture,
] begin
    using ComposedDistributions: named_value_vector

    # A record with a `missing` field: the censored `AbstractVector{>:Missing}`
    # `logpdf` specialisation must still be selected after the batch is
    # converted once at construction.
    data = [
        (onset_admit = 1.5, admit_death = missing),
        (onset_admit = 2.0, admit_death = 3.0),
    ]
    prob = DistributionsInference.to_logdensity(plain_tree, data)
    @test DistributionsInference.observations(prob) === data
    @test prob.scored_data isa Vector{Vector{Union{Missing, Float64}}}
    for i in eachindex(data)
        @test isequal(
            prob.scored_data[i], named_value_vector(plain_tree, data[i])
        )
    end

    x = [2.5]
    reconstructed = DistributionsInference.reconstruct_rows(plain_tree, x)
    rows = DistributionsInference.estimated_rows(plain_tree)
    lp_prior = sum(logpdf(rows[i].prior, x[i]) for i in eachindex(x))
    lp_records = lp_prior +
        sum(r -> Distributions.logpdf(reconstructed, r), data)
    @test DistributionsInference.logdensity(prob, x) ≈ lp_records rtol =
        1.0e-12

    # Records the step-keyed form cannot hold are scored as given.
    odd = [(not_a_step = 1.0,)]
    odd_prob = DistributionsInference.to_logdensity(
        plain_tree, odd
    )
    @test isequal(odd_prob.scored_data, odd)
end

@testitem "logdensity matches the CD reference for a plain tree" setup = [
    ComposedFixture,
] begin
    data = [[0.5, 2.0], [1.0, 3.0]]
    prob = DistributionsInference.to_logdensity(plain_tree, data)

    # Computed with ComposedDistributions 0.1.1 to_logdensity,
    # removed in CD 0.2 (CD#324).
    expected = Dict(
        [1.5] => -5.387924930600233,
        [2.0] => -5.22923288347558,
        [3.2] => -11.063115427505103
    )

    for x in ([1.5], [2.0], [3.2])
        @test DistributionsInference.logdensity(prob, x) ≈ expected[x] rtol =
            1.0e-10
    end
end

@testitem "logdensity matches the CD reference for a non-centred pooled tree" setup = [
    ComposedFixture,
] begin
    data = [[0.5, 2.0, 1.2], [1.0, 3.0, 0.8], [0.9, 1.8, 1.1]]
    prob = DistributionsInference.to_logdensity(
        noncentred_tree, data
    )

    x = [0.1, 0.2, -0.3, 0.4, 0.5]
    # Computed with ComposedDistributions 0.1.1 to_logdensity,
    # removed in CD 0.2 (CD#324).
    @test DistributionsInference.logdensity(prob, x) ≈
        -15.433629679593508 rtol = 1.0e-10
end

@testitem "extra_logprior: a centred pool's hyperparameters can be differentiated" setup = [ComposedFixture] begin
    using ForwardDiff

    # The population's shape carries the tracer while the flat vector is plain
    # floats, so the pooled term is wider than `x`.
    x = [0.3, 0.6]
    function pooled(a)
        pop = Beta(a[1], 3.0)
        tree = compose(
            (
                north = uncertain(Gamma(2.0, 1.0); alpha = pool(:region, pop)),
                south = uncertain(Gamma(2.0, 1.0); alpha = pool(:region, pop)),
            )
        )
        return DistributionsInference.extra_logprior(
            tree, DistributionsInference.reconstruct_rows(tree, x), x,
            DistributionsInference.extra_prior_state(tree)
        )
    end
    reference(a) = logpdf(Beta(a[1], 3.0), x[1]) + logpdf(Beta(a[1], 3.0), x[2])
    @test ForwardDiff.gradient(pooled, [2.0]) ≈
        ForwardDiff.gradient(reference, [2.0])
end

@testitem "extra_logprior: centred-pool term matches a hand computation" setup =
    [ComposedFixture] begin
    x = [0.3, 0.6]
    reconstructed = DistributionsInference.reconstruct_rows(centred_tree, x)
    state = DistributionsInference.extra_prior_state(centred_tree)
    expected = logpdf(centred_pop, x[1]) + logpdf(centred_pop, x[2])
    @test DistributionsInference.extra_logprior(
        centred_tree, reconstructed, x, state
    ) ≈ expected

    # A tree with no centred pooling contributes nothing extra, and its cached
    # state (DI#28) is empty rather than merely unused.
    plain_state = DistributionsInference.extra_prior_state(plain_tree)
    @test isempty(plain_state)
    @test DistributionsInference.extra_logprior(
        plain_tree,
        DistributionsInference.reconstruct_rows(plain_tree, [2.0]), [2.0],
        plain_state
    ) == 0.0
end

@testitem "logdensity matches the CD reference for a centred pooled tree (incl. extra_logprior)" setup = [
    ComposedFixture,
] begin
    data = [[0.4, 0.7], [0.6, 0.5]]
    prob = DistributionsInference.to_logdensity(centred_tree, data)

    x = [0.3, 0.6]
    # Computed with ComposedDistributions 0.1.1 to_logdensity,
    # removed in CD 0.2 (CD#324).
    @test DistributionsInference.logdensity(prob, x) ≈
        -3.0600698871687486 rtol = 1.0e-10
end

@testitem "from_inference: the generic FlexiChains machinery round-trips a pooled, shared tree" setup = [ComposedFixture] begin
    using FlexiChains

    tree = noncentred_tree
    n = DistributionsInference._flat_length(tree)
    # Distinct per-dimension offsets, so a row read back under the wrong
    # dotted name is caught rather than masked by a shared value.
    draws = [[0.05 * i + 0.01 * j for j in 1:n] for i in 1:20]
    chain = DistributionsInference.to_chain(tree, draws)

    # `to_chain`'s own keying/pooling, checked directly against the raw
    # draws it was built from (#89's bug class) — independent of the
    # summarise-then-reconstruct_rows step below.
    rows = DistributionsInference.estimated_rows(tree)
    for (i, row) in enumerate(rows)
        @test vec(chain[row.name]) == [d[i] for d in draws]
    end

    fitted = DistributionsInference.from_inference(tree, chain, mean)
    expected_x = [mean(d[i] for d in draws) for i in 1:n]
    @test fitted == ComposedDistributions.reconstruct(tree, expected_x)

    all_fitted = DistributionsInference.from_inference(
        tree, chain; each = true
    )
    @test length(all_fitted) == length(draws)
    @test all_fitted[end] == ComposedDistributions.reconstruct(tree, draws[end])
end

@testitem "a centred pool fits through Wren, Turing and the unconstrained scale" setup = [ComposedFixture] begin
    using Bijectors, DynamicPPL, ForwardDiff, Wren
    using Random: Xoshiro

    data = [[0.4, 0.7], [0.6, 0.5]]
    x = [0.3, 0.6]
    prob = DistributionsInference.to_logdensity(centred_tree, data)
    expected = DistributionsInference.logdensity(prob, x)

    names = Tuple(
        row.name for row in DistributionsInference.estimated_rows(centred_tree)
    )
    θ = NamedTuple{names}(Tuple(x))
    # `with_priors` wraps the tree without changing what it estimates.
    for obj in (centred_tree, with_priors(centred_tree))
        model = DistributionsInference.to_wren(obj, data)
        @test Wren.logjoint(
            model, Wren.VarNamedTuple(Dict(Wren.@vn(θ) => θ))
        ) ≈ expected

        turing = DistributionsInference.to_turing(obj, data)
        ldf = DynamicPPL.LogDensityFunction(turing)
        @test DynamicPPL.LogDensityProblems.logdensity(ldf, x) ≈ expected
    end

    z = DistributionsInference.to_unconstrained(prob, x)
    back, logjac = DistributionsInference.to_constrained(prob, z)
    @test back ≈ x
    # The transform is the logit on the population's support, `(0, 1)`.
    @test logjac ≈ sum(@. log(x * (1 - x)))

    template = with_priors(centred_tree)
    chain = Wren.nuts(
        Xoshiro(1), DistributionsInference.to_wren(template, data),
        100, 1; adtype = Wren.AutoForwardDiff(), progress = false
    )
    fitted = DistributionsInference.from_inference(
        template, chain, mean
    )
    @test !ComposedDistributions.has_uncertain(fitted)
end

# The three round trips below exercise the trickiest ordering/dedup cases (a
# tied leaf sampled once but read back onto every occurrence; a K-1
# stick-breaking simplex; a pooled member's `.z` latent) through a real
# `to_wren` NUTS chain rather than a hand-built one.

@testitem "to_wren round-trip: shared-tag readback lands on the right leaf" setup = [
    ComposedFixture,
] begin
    using Wren, ForwardDiff, Random

    data = [[0.5, 0.6], [1.0, 0.9], [0.8, 0.7]]
    Random.seed!(23)
    chain = Wren.nuts(
        Random.default_rng(),
        DistributionsInference.to_wren(shared_tree, data), 200, 1;
        adtype = Wren.AutoForwardDiff(), progress = false
    )

    # Exactly one site for the tie, at the tag's dotted name, not one per
    # occurrence.
    fitted = DistributionsInference.from_inference(
        shared_tree, chain, mean
    )
    @test ComposedDistributions.event(fitted, :a) ==
        ComposedDistributions.event(fitted, :b)
    @test !ComposedDistributions.has_uncertain(fitted)
end

@testitem "to_wren round-trip: Dirichlet branch_probs stick coordinate" setup = [
    ComposedFixture,
] begin
    using Wren, ForwardDiff, Random, Distributions

    data = [0.8, 1.5, 2.2, 0.6]
    Random.seed!(7)
    chain = Wren.nuts(
        Random.default_rng(),
        DistributionsInference.to_wren(resolve_tree, data), 200, 1;
        adtype = Wren.AutoForwardDiff(), progress = false
    )

    fitted = DistributionsInference.from_inference(
        resolve_tree, chain, mean
    )
    @test !ComposedDistributions.has_uncertain(fitted)
    p = collect(values(Distributions.probs(fitted)))
    @test sum(p) ≈ 1.0
end

@testitem "to_wren round-trip: non-centred pooled tree" setup = [
    ComposedFixture,
] begin
    using Wren, ForwardDiff, Random

    data = [[0.5, 2.0, 1.2], [1.0, 3.0, 0.8], [0.9, 1.8, 1.1]]
    Random.seed!(13)
    # Keep initial stepsize small so DynamicHMC leapfrog does not overshoot
    # `exp(μ + exp(log_σ) * z)` to 0.0 on the unconstrained hierarchical
    # funnel.
    chain = Wren.nuts(
        Random.default_rng(),
        DistributionsInference.to_wren(noncentred_tree, data),
        200, 1;
        adtype = Wren.AutoForwardDiff(), progress = false,
        init = Wren.FromUnconstrainedInterval(-0.1, 0.1),
        initial_stepsize = 0.01
    )

    fitted = DistributionsInference.from_inference(
        noncentred_tree, chain, mean
    )
    @test !ComposedDistributions.has_uncertain(fitted)
    @test ComposedDistributions.event(fitted, :north) isa Distributions.Gamma
    @test ComposedDistributions.event(fitted, :east) isa Distributions.Gamma
    @test ComposedDistributions.event(fitted, :south) isa Distributions.Gamma
end

@testitem "uncertain(tree) with no_prior() rows takes the default priors" setup = [ComposedFixture] begin
    using ComposedDistributions: sequential, uncertain
    using LogDensityProblems, Random
    plain = sequential(:a => Gamma(2.0, 1.0), :b => LogNormal(0.5, 0.5))
    tree = uncertain(plain)
    rows = DistributionsInference.parameter_rows(tree)
    @test [row.name for row in rows] ==
        Symbol.(["a.alpha", "a.theta", "b.mu", "b.sigma"])
    @test all(row -> row.prior isa Distributions.Distribution, rows)
    @test DistributionsInference._flat_length(tree) == 4
    @test length(DistributionsInference.estimated_rows(tree)) == 4
    data = [rand(Random.Xoshiro(i), plain) for i in 1:50]
    prob = DistributionsInference.to_logdensity(tree, data)
    x = Float64[row.value for row in rows]
    @test isfinite(LogDensityProblems.logdensity(prob, x))
    @test DistributionsInference.reconstruct_rows(tree, x) isa
        ComposedDistributions.Sequential
end

@testitem "a tree truncated on one event is fitted through its tree" setup = [
    ComposedFixture,
] begin
    using ComposedDistributions: sequential, TruncatedTree
    tree = sequential(
        (
            infection_onset = uncertain(
                Gamma(2.0, 1.5); alpha = LogNormal(log(2.0), 0.2)
            ),
            onset_admit = LogNormal(0.5, 0.4),
        )
    )
    truncated_tree = truncated(tree; on = :admit)
    @test DistributionsInference._flat_length(truncated_tree) == 1
    estimated = DistributionsInference.estimated_rows(truncated_tree)
    @test [r.name for r in estimated] == [Symbol("infection_onset.alpha")]

    fitted = DistributionsInference.reconstruct_rows(truncated_tree, [2.2])
    @test fitted isa TruncatedTree{:admit}

    data = [
        (infection = 0.0, onset = 3.0, admit = 4.5, obs_time = 12.0),
        (infection = 0.0, onset = 2.5, admit = 3.5, obs_time = 10.0),
    ]
    prob = DistributionsInference.to_logdensity(
        truncated_tree, data
    )
    lp_prior = logpdf(only(estimated).prior, 2.2)
    lp_records = sum(r -> logpdf(fitted, r), data)
    @test DistributionsInference.logdensity(prob, [2.2]) ≈
        lp_prior + lp_records
end

@testitem "a bare uncertain leaf is fitted without a tree around it" setup = [
    ComposedFixture,
] begin
    using ComposedDistributions: uncertain
    using Random: Xoshiro
    leaf = uncertain(
        Gamma(2.0, 1.5);
        alpha = LogNormal(log(2.0), 0.2), theta = LogNormal(log(1.5), 0.2)
    )
    rows = DistributionsInference.parameter_rows(leaf)
    @test [r.name for r in rows] == [:alpha, :theta]
    @test DistributionsInference._flat_length(leaf) == 2
    @test length(DistributionsInference.estimated_rows(leaf)) == 2
    fitted = DistributionsInference.reconstruct_rows(leaf, [2.5, 1.0])
    @test fitted == Gamma(2.5, 1.0)

    data = rand(Xoshiro(1), Gamma(3.0, 1.0), 50)
    prob = DistributionsInference.to_logdensity(leaf, data)
    x = [2.5, 1.0]
    lp_prior = sum(logpdf(rows[i].prior, x[i]) for i in eachindex(x))
    lp_data = sum(logpdf(Gamma(2.5, 1.0), y) for y in data)
    @test DistributionsInference.logdensity(prob, x) ≈ lp_prior + lp_data
end

@testitem "event-keyed records of a from_event tree are scored" setup = [
    ComposedFixture,
] begin
    using ComposedDistributions: compose, compete, from_event, uncertain
    case = compose(
        (
            infection_onset = uncertain(
                LogNormal(1.5, 0.5); mu = Normal(1.5, 0.5)
            ),
            isolation = compete(
                :self => from_event(:onset, Exponential(2.0)),
                :traced => Gamma(4.0, 2.0),
            ),
        )
    )
    data = [
        (infection = 0.0, onset = 4.0, self = 5.0, traced = missing),
        (infection = 0.0, onset = 3.0, self = 4.5, traced = missing),
    ]
    prob = DistributionsInference.to_logdensity(case, data)
    x = [1.4]
    rows = DistributionsInference.estimated_rows(case)
    reconstructed = DistributionsInference.reconstruct_rows(case, x)
    lp_prior = sum(logpdf(rows[i].prior, x[i]) for i in eachindex(x))
    lp_records = lp_prior + sum(r -> logpdf(reconstructed, r), data)
    @test isfinite(DistributionsInference.logdensity(prob, x))
    @test DistributionsInference.logdensity(prob, x) ≈ lp_records rtol =
        1.0e-12
end

@testitem "a centred pool fits a location below zero" setup = [
    ComposedFixture, OptimFit,
] begin
    using Random

    # The delay is positive but its location parameter is not.
    population = Normal(-0.5, 0.3)
    leaf(mu) = uncertain(
        LogNormal(mu, 0.4); mu = pool(:site, population; noncentred = false)
    )
    tree = compose((north = leaf(-0.4), south = leaf(-0.4)))
    truth = (-0.9, -0.2)
    rng = Xoshiro(1)
    data = [[rand(rng, LogNormal(mu, 0.4)) for mu in truth] for _ in 1:2000]

    prob = DistributionsInference.to_logdensity(
        tree, data; unconstrained = true
    )
    z = DistributionsInference.to_unconstrained(prob, collect(truth))
    @test isfinite(LogDensityProblems.logdensity(prob, z))

    fitted = optim_fit(tree, data)
    locations = [leaf.μ for leaf in fitted.components]
    @test locations ≈ collect(truth) atol = 0.05
end

@testitem "every parameter keeps its value through the transform" setup = [
    ComposedFixture,
] begin
    using Bijectors
    using ComposedDistributions: param_names, param_supports
    using DistributionsInference: to_constrained, to_logdensity,
        to_unconstrained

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
        DistributionsInference.NegBin(2.0, 0.5),
    ]
    # A centred pool has no prior of its own, so its transform comes from the
    # range alone. The population allows every value.
    population = Normal(0.0, 10.0)
    for leaf in leaves
        for (name, range) in zip(param_names(leaf), param_supports(leaf))
            tree = compose(
                (
                    x = uncertain(
                        leaf; name => pool(:g, population; noncentred = false)
                    ),
                )
            )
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
    ComposedFixture,
] begin
    # A family ComposedDistributions has no ranges for.
    struct RangelessDelay{T <: Real} <: ContinuousUnivariateDistribution
        shape::T
    end
    Distributions.params(d::RangelessDelay) = (d.shape,)
    Distributions.logpdf(d::RangelessDelay, x::Real) = logpdf(Gamma(d.shape), x)
    Distributions.minimum(::RangelessDelay) = 0.0
    Distributions.maximum(::RangelessDelay) = Inf

    member(population) = compose(
        (
            x = uncertain(
                RangelessDelay(2.0);
                shape = pool(:g, population; noncentred = false)
            ),
        )
    )
    # The bounds of a fixed population are enough.
    row = only(DistributionsInference.estimated_rows(member(Gamma(2.0, 1.0))))
    @test row.support == (0.0, Inf)
    # They are not when they can move with a hyperparameter.
    moving = uncertain(Gamma(2.0, 1.0); alpha = LogNormal(0.0, 1.0))
    @test_throws "`x.shape` is not known" DistributionsInference.to_logdensity(
        member(moving), [[1.0]]
    )
    # No default prior can be chosen either.
    free = compose(
        (
            x = uncertain(
                RangelessDelay(2.0); shape = ComposedDistributions.no_prior()
            ),
        )
    )
    @test_throws "`x.shape` is not known" parameter_rows(free)
end

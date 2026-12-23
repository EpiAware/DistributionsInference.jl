# The PPL-neutral log-density engine: `to_logdensity`/`logdensity`
# over a fit-protocol object, its direct `LogDensityProblems` implementation
# (a hard dep, no glue extension), and the acceptance criterion for #2.

@testitem "engine: to_logdensity/logdensity evaluate the estimated posterior" setup = [ToyFixture] begin
    leaf = ToyGammaLeaf(2.0, 1.0, LogNormal(log(2.0), 0.2))
    data = [1.5, 2.0, 3.2, 2.8, 1.9, 4.1, 2.5, 3.0]
    prob = DistributionsInference.to_logdensity(leaf, data)

    @test DistributionsInference._flat_length(leaf) == 1
    x = [2.5]
    expected = logpdf(LogNormal(log(2.0), 0.2), 2.5) +
        sum(y -> logpdf(Gamma(2.5, leaf.scale), y), data)
    @test DistributionsInference.logdensity(prob, x) ≈ expected

    # An object that estimates nothing is refused by the verb; the engine
    # struct itself still evaluates it, as just the data likelihood.
    fixed_leaf = ToyGammaLeaf(2.0, 1.0)
    @test_throws(
        ArgumentError,
        DistributionsInference.to_logdensity(fixed_leaf, data),
    )
    fixed_prob = DistributionsInference.FitLogDensity(
        fixed_leaf, data, DistributionsInference._default_loglik
    )
    @test DistributionsInference._flat_length(fixed_leaf) == 0
    @test DistributionsInference.logdensity(fixed_prob, Float64[]) ≈
        sum(y -> logpdf(Gamma(2.0, 1.0), y), data)

    @test_throws DimensionMismatch DistributionsInference.logdensity(
        prob, Float64[]
    )
    @test_throws DimensionMismatch DistributionsInference.logdensity(
        prob, [1.0, 2.0]
    )
end

@testitem "engine: a Float32 flat vector scores against Float64 priors" setup = [ToyFixture] begin
    leaf = ToyGammaLeaf(2.0, 1.0, LogNormal(log(2.0), 0.2))
    data = [1.5, 2.0, 3.2, 2.8, 1.9, 4.1, 2.5, 3.0]
    prob = DistributionsInference.to_logdensity(leaf, data)
    reference = DistributionsInference.logdensity(prob, [2.5])
    scored = DistributionsInference.logdensity(prob, Float32[2.5])
    @test scored ≈ reference rtol = 1.0e-5
end

@testitem "engine: a prior's hyperparameters can be differentiated" begin
    using DistributionsInference, Distributions, ForwardDiff

    # The prior carries the tracer while the flat vector is plain floats, so
    # the term is wider than `x`.
    struct HyperLeaf{S <: Real}
        shape::S
        scale::Float64
        mu::Any
    end
    function Distributions.logpdf(d::HyperLeaf, y::Real)
        return logpdf(Gamma(d.shape, d.scale), y)
    end
    function DistributionsInference.parameter_rows(d::HyperLeaf)
        return [
            (
                name = :shape, value = d.shape, prior = LogNormal(d.mu, 0.2),
                support = (0.0, Inf),
            ),
            (
                name = :scale, value = d.scale, prior = nothing,
                support = (0.0, Inf),
            ),
        ]
    end
    function DistributionsInference.reconstruct_rows(
            d::HyperLeaf, x::AbstractVector
        )
        return HyperLeaf(x[1], d.scale, d.mu)
    end

    data = [1.5, 2.0, 3.2]
    score(m) = DistributionsInference.logdensity(
        DistributionsInference.to_logdensity(
            HyperLeaf(2.0, 1.0, m[1]), data
        ), [2.0]
    )
    # d/dmu of the LogNormal log-density at 2.0
    expected(m) = (log(2.0) - m) / 0.2^2
    @test ForwardDiff.gradient(score, [0.5])[1] ≈ expected(0.5)
end

@testitem "engine: hyperparameters of mixed prior types can be differentiated" begin
    using DistributionsInference, Distributions, ForwardDiff

    # Two estimated rows with different prior families, both carrying the
    # tracer in their hyperparameters while the flat vector is plain floats.
    struct MixedHyperLeaf{S <: Real, C <: Real}
        shape::S
        scale::C
        mu::Any
    end
    function DistributionsInference.parameter_rows(d::MixedHyperLeaf)
        return [
            (
                name = :shape, value = d.shape, prior = LogNormal(d.mu, 0.2),
                support = (0.0, Inf),
            ),
            (
                name = :scale, value = d.scale,
                prior = Gamma(2.0 + d.mu, 0.5), support = (0.0, Inf),
            ),
        ]
    end
    function DistributionsInference.reconstruct_rows(
            d::MixedHyperLeaf, x::AbstractVector
        )
        return MixedHyperLeaf(x[1], x[2], d.mu)
    end

    no_data = (obj, data) -> 0.0
    score(m) = DistributionsInference.logdensity(
        DistributionsInference.to_logdensity(
            MixedHyperLeaf(2.0, 1.5, m[1]), Float64[]; loglik = no_data
        ), [2.0, 1.5]
    )
    reference(m) = logpdf(LogNormal(m[1], 0.2), 2.0) +
        logpdf(Gamma(2.0 + m[1], 0.5), 1.5)
    @test ForwardDiff.gradient(score, [0.5]) ≈
        ForwardDiff.gradient(reference, [0.5])
end

@testitem "engine: priors of interleaved types are scored at their own positions" begin
    using DistributionsInference, Distributions

    priors = [
        LogNormal(0.0, 1.0), Gamma(2.0, 1.0), LogNormal(0.5, 0.3),
        Normal(0.0, 2.0), Gamma(3.0, 0.5), Uniform(0.0, 4.0),
        LogNormal(-0.2, 0.8),
    ]
    x = [1.2, 0.7, 2.1, -0.4, 1.5, 2.2, 0.9]
    rows = [
        (
            name = Symbol(:p, i), value = x[i], prior = priors[i],
            support = (-Inf, Inf),
        )
            for i in eachindex(priors)
    ]
    prob = DistributionsInference.to_logdensity(
        rows, Float64[]; loglik = (obj, data) -> 0.0
    )

    # Four groups, each holding its positions in the original order.
    groups = prob.grouped_priors
    @test [group.slots for group in groups] == [[1, 3, 7], [2, 5], [4], [6]]
    @test DistributionsInference.logdensity(prob, x) ≈
        sum(logpdf(priors[i], x[i]) for i in eachindex(x))
    @test @inferred(DistributionsInference.logdensity(prob, x)) isa Float64
end

@testitem "engine: a bare row vector is fully fittable end-to-end" begin
    using DistributionsInference, Distributions

    rows = [
        (
            name = :shape, value = 2.0, prior = LogNormal(0.0, 0.2),
            support = (0.0, Inf),
        ),
        (name = :scale, value = 1.0, prior = nothing, support = (0.0, Inf)),
    ]

    # A loglik reading the reconstructed row vector directly, no wrapper
    # object needed.
    loglik(built, data) = sum(
        y -> logpdf(Gamma(built[1].value, built[2].value), y), data
    )

    data = [1.5, 2.0, 3.2]
    prob = DistributionsInference.to_logdensity(
        rows, data; loglik = loglik
    )
    x = [2.5]
    expected = logpdf(LogNormal(0.0, 0.2), 2.5) +
        sum(y -> logpdf(Gamma(2.5, 1.0), y), data)
    @test DistributionsInference.logdensity(prob, x) ≈ expected
end

@testitem "engine: a fit of a bare row vector reads back" begin
    using DistributionsInference, Distributions, ForwardDiff
    using DistributionsInference: from_inference, to_logdensity
    using Statistics: mean

    # `:size` is also a field of `Vector`, which must not be taken for the
    # parameter's own storage.
    rows = [
        (
            name = name, value = 1.0, prior = LogNormal(0.0, 0.5),
            support = (0.0, Inf),
        ) for name in (:mean, :size)
    ]
    rebuilt = DistributionsInference.reconstruct_rows(rows, [1.5, 2.0])
    @test isconcretetype(eltype(rebuilt))
    @test [row.value for row in rebuilt] == [1.5, 2.0]
    @test DistributionsInference.reconstruct_rows(rows, [1, 2]) ==
        DistributionsInference.reconstruct_rows(rows, [1.0, 2.0])

    draws = [1.0 2.0 3.0; 4.0 5.0 6.0]
    fitted = from_inference(rows, draws, mean)
    @test [row.value for row in fitted] == [2.0, 5.0]
    each = from_inference(rows, draws; each = true)
    @test [row.value for row in each[2]] == [2.0, 5.0]

    loglik(built, data) = logpdf(Gamma(built[1].value, built[2].value), data)
    prob = to_logdensity(rows, 1.5; loglik = loglik)
    score = x -> DistributionsInference.logdensity(prob, x)
    grad = ForwardDiff.gradient(score, [1.5, 2.0])
    h = 1.0e-6
    @test grad[2] ≈ (score([1.5, 2.0 + h]) - score([1.5, 2.0 - h])) / 2h rtol =
        1.0e-6
end

@testitem "engine: a custom loglik reducer is honoured" setup = [
    ToyFixture,
] begin
    leaf = ToyGammaLeaf(2.0, 1.0, LogNormal(log(2.0), 0.2))
    data = [1.5, 2.0, 3.2]
    double_count = (obj, d) -> 2 * sum(y -> logpdf(obj, y), d)
    prob = DistributionsInference.to_logdensity(
        leaf, data; loglik = double_count
    )

    x = [2.5]
    expected = logpdf(LogNormal(log(2.0), 0.2), 2.5) +
        2 * sum(y -> logpdf(Gamma(2.5, leaf.scale), y), data)
    @test DistributionsInference.logdensity(prob, x) ≈ expected
end

@testitem "engine: LogDensityProblems interface conformance" setup = [
    ToyFixture,
] begin
    using LogDensityProblems

    leaf = ToyGammaLeaf(2.0, 1.0, LogNormal(log(2.0), 0.2))
    data = [1.5, 2.0, 3.2, 2.8, 1.9, 4.1, 2.5, 3.0]
    prob = DistributionsInference.to_logdensity(leaf, data)

    @test LogDensityProblems.dimension(prob) ==
        DistributionsInference._flat_length(leaf) == 1
    @test LogDensityProblems.capabilities(typeof(prob)) ==
        LogDensityProblems.LogDensityOrder{0}()

    x = [2.5]
    @test LogDensityProblems.logdensity(prob, x) ==
        DistributionsInference.logdensity(prob, x)

    fixed_leaf = ToyGammaLeaf(2.0, 1.0)
    fixed_prob = DistributionsInference.FitLogDensity(
        fixed_leaf, data, DistributionsInference._default_loglik
    )
    @test LogDensityProblems.dimension(fixed_prob) == 0
    @test LogDensityProblems.logdensity(fixed_prob, Float64[]) ≈
        sum(y -> logpdf(Gamma(2.0, 1.0), y), data)
end

@testitem "engine: extra_prior_state is computed once at construction, not per logdensity call" begin
    using DistributionsInference, Distributions

    # The counter pins that `extra_prior_state` runs once at
    # `to_logdensity` construction, not per `logdensity`
    # evaluation (DI#28).
    calls = Ref(0)

    struct CountedLeaf
        shape::Float64
        scale::Float64
    end

    Distributions.logpdf(d::CountedLeaf, y::Real) = logpdf(
        Gamma(d.shape, d.scale), y
    )

    function DistributionsInference.parameter_rows(d::CountedLeaf)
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

    function DistributionsInference.reconstruct_rows(
            d::CountedLeaf, x::AbstractVector
        )
        return CountedLeaf(x[1], d.scale)
    end

    DistributionsInference.extra_prior_state(::CountedLeaf) = (
        calls[] += 1; nothing
    )

    leaf = CountedLeaf(2.0, 1.0)
    data = [1.5, 2.0, 3.2]
    prob = DistributionsInference.to_logdensity(leaf, data)
    @test calls[] == 1

    for x in ([2.0], [2.5], [3.0], [1.8])
        DistributionsInference.logdensity(prob, x)
    end
    @test calls[] == 1
end

@testitem "engine: the concrete-field guard's candidate list is computed once at construction, not per logdensity call" begin
    using DistributionsInference, Distributions

    # The counter pins that the concrete-field guard's candidate list is built
    # once at construction, not per `logdensity` evaluation (DI#48, which
    # reintroduced the anti-pattern #41 had just fixed). `parameter_rows` runs
    # only via `estimated_rows`'s generic default.
    calls = Ref(0)

    struct GuardCountedLeaf{S <: Real}
        shape::S
        scale::Float64
    end

    Distributions.logpdf(d::GuardCountedLeaf, y::Real) = logpdf(
        Gamma(d.shape, d.scale), y
    )

    function DistributionsInference.parameter_rows(d::GuardCountedLeaf)
        calls[] += 1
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

    function DistributionsInference.reconstruct_rows(
            d::GuardCountedLeaf, x::AbstractVector
        )
        return GuardCountedLeaf(x[1], d.scale)
    end

    leaf = GuardCountedLeaf(2.0, 1.0)
    data = [1.5, 2.0, 3.2]
    prob = DistributionsInference.to_logdensity(leaf, data)
    @test calls[] == 1

    for x in ([2.0], [2.5], [3.0], [1.8])
        DistributionsInference.logdensity(prob, x)
    end
    @test calls[] == 1
end

@testitem "engine acceptance: toy protocol object fits end-to-end via an LDP sampler" setup = [ToyFixture] begin
    using LogDensityProblems
    using Random

    # The scale is fixed at its true value, so only the shape is estimated.
    rng = Random.Xoshiro(1)
    true_shape = 3.0
    scale = 1.5
    data = rand(rng, Gamma(true_shape, scale), 500)

    leaf = ToyGammaLeaf(2.0, scale, LogNormal(log(2.0), 0.5))
    prob = DistributionsInference.to_logdensity(leaf, data)
    @test LogDensityProblems.dimension(prob) == 1

    # Hand-rolled rather than a sampler package, so
    # `LogDensityProblems.logdensity` is the only contact point.
    function metropolis(prob, x0; n = 4000, step = 0.15, rng = rng)
        x = copy(x0)
        lp = LogDensityProblems.logdensity(prob, x)
        draws = Vector{Vector{Float64}}(undef, n)
        for i in 1:n
            prop = x .+ step .* randn(rng, length(x))
            if any(<=(0), prop)
                draws[i] = copy(x)
                continue
            end
            lp_prop = LogDensityProblems.logdensity(prob, prop)
            if log(rand(rng)) < lp_prop - lp
                x, lp = prop, lp_prop
            end
            draws[i] = copy(x)
        end
        return draws
    end

    draws = metropolis(prob, [2.0])
    burn = draws[1001:end]
    post_mean = sum(first, burn) / length(burn)

    # Closer to the true shape than the prior mean: a real fit, not merely a
    # runnable loop.
    prior_mean = mean(LogNormal(log(2.0), 0.5))
    @test abs(post_mean - true_shape) < abs(prior_mean - true_shape)
    @test abs(post_mean - true_shape) < 0.5

    fitted = DistributionsInference.reconstruct_rows(leaf, [post_mean])
    @test fitted.scale == scale
    @test fitted.shape ≈ post_mean
end

@testitem "FitLogDensity accessors: template/observations/flat_priors match direct field access" setup = [
    ToyFixture,
] begin
    using DistributionsInference, Distributions

    leaf = ToyGammaLeaf(2.0, 1.0, LogNormal(log(2.0), 0.2))
    data = [1.5, 2.0, 3.2]
    prob = DistributionsInference.to_logdensity(leaf, data)

    @test DistributionsInference.template(prob) === leaf
    @test DistributionsInference.template(prob) === prob.obj
    @test DistributionsInference.observations(prob) === data
    @test DistributionsInference.observations(prob) === prob.data
    @test DistributionsInference.flat_priors(prob) == [leaf.shape_prior]
    @test DistributionsInference.flat_priors(prob) === prob.flat_priors
end

@testitem "FitLogDensity: scored_data defaults to data, custom loglik sees the untouched data (#115)" setup = [
    ToyFixture,
] begin
    leaf = ToyGammaLeaf(2.0, 1.0, LogNormal(log(2.0), 0.2))
    data = [1.5, 2.0, 3.2]

    # No batch-conversion hook registered for `ToyGammaLeaf`: the internal
    # scoring batch is exactly `data`, not a copy.
    default_prob = DistributionsInference.to_logdensity(leaf, data)
    @test default_prob.scored_data === data

    # A caller-supplied `loglik` always receives the untouched `data`, even
    # though a `_prepare_scored_data` hook could in principle exist for this
    # object/data shape: only the default reducer's batch may be swapped.
    seen = Ref{Any}(nothing)
    capture_loglik(obj, d) = (seen[] = d; sum(y -> logpdf(obj, y), d))
    custom_prob = DistributionsInference.to_logdensity(
        leaf, data; loglik = capture_loglik
    )
    @test custom_prob.scored_data === data
    DistributionsInference.logdensity(custom_prob, [2.5])
    @test seen[] === data
end

@testitem "repeated records are scored once and counted" setup = [
    ToyFixture,
] begin
    using DistributionsInference: to_logdensity, logdensity, NegBin

    # A law that counts how often it is asked for a density.
    calls = Ref(0)
    struct CountingLeaf{S <: Real}
        shape::S
        calls::Base.RefValue{Int}
    end
    function Distributions.logpdf(d::CountingLeaf, x)
        d.calls[] += 1
        return logpdf(Gamma(d.shape, 1.0), x)
    end
    DistributionsInference.parameter_rows(d::CountingLeaf) = [
        (
            name = :shape, value = d.shape, prior = LogNormal(0.0, 1.0),
            support = (0.0, Inf),
        ),
    ]
    function DistributionsInference.reconstruct_rows(
            d::CountingLeaf, x::AbstractVector
        )
        return CountingLeaf(x[1], d.calls)
    end
    each(d, data) = sum(y -> logpdf(d, y), data)

    leaf = CountingLeaf(2.0, calls)
    data = [1.0, 3.0, 1.0, 2.0, 1.0, 3.0]
    counted = to_logdensity(leaf, data)
    calls[] = 0
    value = logdensity(counted, [2.5])
    @test calls[] == 3
    @test value ≈ logdensity(to_logdensity(leaf, data; loglik = each), [2.5])
    @test counted.data === data

    # Too few repeats to be worth it.
    distinct = [1.0, 3.0, 1.0, 2.0]
    @test to_logdensity(leaf, distinct).scored_data === distinct

    # Integer records, and records that are vectors.
    counts = [0, 2, 2, 0, 1, 0, 2]
    law = NegBin(1.5, 0.8)
    @test logdensity(to_logdensity(law, counts), [1.2, 0.6]) ≈ logdensity(
        to_logdensity(law, counts; loglik = each), [1.2, 0.6]
    )
end

@testitem "repeated records of a composed distribution are counted" setup = [
    ComposedFixture,
] begin
    using DistributionsInference: to_logdensity, logdensity

    each(d, data) = sum(y -> logpdf(d, y), data)
    records = [[1.0, 2.0], [1.0, missing], [1.0, 2.0], [1.0, missing]]
    named = [(onset_admit = r[1], admit_death = r[2]) for r in records]
    for data in (records, named)
        prob = to_logdensity(plain_tree, data)
        @test length(prob.scored_data.records) == 2
        @test logdensity(prob, [2.2]) ≈
            logdensity(to_logdensity(plain_tree, data; loglik = each), [2.2])
    end
end

@testitem "dated records of a composed distribution are counted" begin
    using ComposedDistributions, Distributions
    using DistributionsInference: to_logdensity, logdensity

    each(d, data) = sum(y -> logpdf(d, y), data)
    chain = sequential(
        (
            onset_admit = uncertain(
                Gamma(2.0, 1.0); alpha = LogNormal(log(2.0), 0.2)
            ),
            admit_death = LogNormal(0.5, 0.4),
        )
    )
    # Two sets of delays, each seen on three dates.
    dated = [
        (onset = day, admit = day + gap, death = day + gap + 3, interval = 1)
            for gap in (1, 2) for day in (4, 19, 230)
    ]
    waiting = [
        (onset = day, admit = missing, death = missing, obs_time = day + 9)
            for day in (4, 19, 230)
    ]
    for (data, distinct) in ((dated, 2), (waiting, 1))
        prob = to_logdensity(chain, data)
        @test length(prob.scored_data.records) == distinct
        @test prob.data === data
        @test logdensity(prob, [2.2]) ≈
            logdensity(to_logdensity(chain, data; loglik = each), [2.2])
    end

    # Any other field keeps records as they were given.
    coded = [(; r..., id = i) for (i, r) in enumerate(dated)]
    @test isequal(to_logdensity(chain, coded).scored_data, coded)
end

@testitem "a value outside its range scores -Inf" begin
    using DistributionsInference, Distributions
    using DistributionsInference: logdensity, to_logdensity
    using ForwardDiff

    # A prior that is wider than the range of a shape.
    wide = with_priors(
        Gamma(2.0, 2.0); priors = Dict(:alpha => Normal(2.0, 2.0))
    )
    prob = to_logdensity(wide, [0.2, 0.4])
    @test logdensity(prob, [-1.5, 2.0]) == -Inf
    @test logdensity(prob, [-0.5, 2.0]) == -Inf
    @test isfinite(logdensity(prob, [1.5, 2.0]))
    @test iszero(ForwardDiff.gradient(x -> logdensity(prob, x), [-0.5, 2.0]))
    # At the end of a range the law may not exist, or it may.
    for (count, expected) in ((0, 0.0), (1, -Inf))
        counts = to_logdensity(Poisson(1.0), [count])
        @test logdensity(counts, [0.0]) ==
            logpdf(only(counts.flat_priors), 0.0) + expected
    end
    for d in (Gamma(2.0, 1.0), Weibull(2.0, 1.0), Normal(2.0, 1.0))
        @test logdensity(to_logdensity(d, [0.2, 0.4]), [1.0, 0.0]) == -Inf
    end
    # A value that is not a number is not hidden.
    @test isnan(logdensity(prob, [NaN, 2.0]))
end

@testitem "two parameters with one name are refused" begin
    using DistributionsInference, Distributions
    using DistributionsInference: to_chain, to_logdensity

    row(value) = (
        name = :shape, value, prior = LogNormal(0.0, 1.0), support = (0.0, Inf),
    )
    rows = [row(1.0), row(2.0)]
    @test_throws "more than once: shape" to_logdensity(
        rows, [1.0]; loglik = (obj, data) -> 0.0
    )
    @test_throws "more than once: shape" to_chain(rows, [1.0 2.0; 3.0 4.0])
end

@testitem "no data gives the prior" begin
    using DistributionsInference, Distributions
    using DistributionsInference: logdensity, to_logdensity
    using ForwardDiff

    d = Gamma(2.0, 1.0)
    x = [1.5, 0.7]
    prior(x) = sum(
        logpdf(row.prior, v) for (row, v) in zip(parameter_rows(d), x)
    )
    prob = to_logdensity(d, Float64[])
    @test logdensity(prob, x) ≈ prior(x)
    @test ForwardDiff.gradient(y -> logdensity(prob, y), x) ≈
        ForwardDiff.gradient(prior, x)
    @inferred logdensity(prob, x)
end

@testitem "a prior whose bound is differentiated" begin
    using DistributionsInference, Distributions, ForwardDiff
    using DistributionsInference: logdensity, to_logdensity

    function score(bound)
        priors = Dict(:alpha => Uniform(0.0, bound))
        d = with_priors(Gamma(2.0, 1.0); priors)
        return logdensity(to_logdensity(d, [1.0, 2.0]), [1.5, 1.0])
    end
    # Only the density of the prior, one over the bound, depends on it.
    @test ForwardDiff.derivative(score, 3.5) ≈ -1 / 3.5
end

@testitem "a law that does not exist scores -Inf" begin
    using DistributionsInference, Distributions
    using ComposedDistributions: sequential, uncertain
    using DistributionsInference: logdensity, to_logdensity

    # No spread, with an observation at the mean.
    @test logdensity(to_logdensity(Normal(0.0, 1.0), [0.3]), [0.3, 0.0]) == -Inf
    # Bounds in the wrong order, also in a tree.
    uniform = uncertain(
        Uniform(0.0, 5.0); a = Normal(0.0, 2.0), b = Normal(5.0, 2.0)
    )
    tree = sequential(:x => uniform, :y => LogNormal(0.0, 1.0))
    @test logdensity(to_logdensity(uniform, [0.3]), [3.0, 1.0]) == -Inf
    @test logdensity(to_logdensity(tree, [[0.3, 1.0]]), [3.0, 1.0]) == -Inf
end

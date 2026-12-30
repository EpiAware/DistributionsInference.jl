# The unconstrained scale: `to_constrained`, `to_unconstrained` and
# `to_logdensity(...; unconstrained = true)`.

@testitem "each prior gives its own transform" setup = [Fits] begin
    using Bijectors

    # An identity, a log and a logit. The values land in disjoint places, so a
    # swapped row shows.
    rows = [
        row(:mu, -1.5, Normal(0.0, 2.0), (-Inf, Inf)),
        row(:sigma, 2.0, truncated(Normal(1.0, 1.0); lower = 0.0)),
        row(:p, 0.4, Beta(2.0, 2.0), (0.0, 1.0)),
    ]
    prob = to_logdensity(rows, data; loglik = no_data)
    z = [-1.5, 2.0, 0.6]
    x, logjac = to_constrained(prob, z)
    logistic = 1 / (1 + exp(-0.6))
    @test x ≈ [-1.5, exp(2.0), logistic]
    @test logjac ≈ 2.0 + log(logistic * (1 - logistic))
    @test to_unconstrained(prob, x) ≈ z

    # The density on the new scale, by the package that owns the transforms.
    target = sum(
        logpdf(Bijectors.transformed(r.prior), v) for (r, v) in zip(rows, z)
    )
    @test logdensity(prob, x) + logjac ≈ target

    # The start point is the value each row was built with.
    @test to_unconstrained(prob) == to_unconstrained(prob, values_of(rows))
    @test first(to_constrained(prob, to_unconstrained(prob))) ≈ values_of(rows)

    @test_throws DimensionMismatch to_constrained(prob, z[1:2])
    @test_throws DimensionMismatch to_unconstrained(prob, x[1:2])

    # A value at the end of its range is not a start an optimiser can leave.
    @test_throws ["ArgumentError", "`sigma`"] to_unconstrained(
        prob, [-1.5, 0.0, 0.4]
    )
    @test_throws "`sigma`, `p`" to_unconstrained(prob, [-1.5, 0.0, 1.0])
end

@testitem "a problem that estimates nothing transforms the empty vector" setup =
    [Fits] begin
    using Bijectors

    prob = InferenceAdapters.FitLogDensity(fixed_leaf, data, no_data)
    x, logjac = to_constrained(prob, Float64[])
    @test isempty(x)
    @test logjac == 0.0
    @test from_inference(prob, Float64[]) == fixed_leaf
end

@testitem "a row scored by extra_logprior is transformed by its support" setup =
    [Fits] begin
    using Bijectors

    prob = to_logdensity(NoPriorLeaf(2.0, 1.0), data; loglik = no_data)
    x, logjac = to_constrained(prob, [0.1])
    @test x ≈ [exp(0.1)]
    @test logjac ≈ 0.1
    @test to_unconstrained(prob, x) ≈ [0.1]
    # There is no density outside the support.
    @test logdensity(prob, x) ≈ -0.5 * exp(0.1)^2
    @test logdensity(prob, [-1.0]) == -Inf
end

@testitem "the flat density of each kind of support" setup = [Fits] begin
    using InferenceAdapters: SupportFlat
    using Bijectors, Random

    for (lower, upper) in ((0, Inf), (-Inf, 2.0), (1.0, 3.0), (-Inf, Inf))
        d = SupportFlat(lower, upper)
        x = rand(Xoshiro(1), d)
        @test insupport(d, x)
        @test logpdf(d, x) == 0.0
        @test bijector(d) == Bijectors.TruncatedBijector(lower, upper)
    end
    @test logpdf(SupportFlat(0.0, 1.0), 2.0) == -Inf
end

@testitem "the unconstrained problem adds the log Jacobian" setup = [
    Fits,
] begin
    using Bijectors, ForwardDiff

    plain = to_logdensity(two_leaf, data)
    prob = to_logdensity(two_leaf, data; unconstrained = true)
    @test plain isa InferenceAdapters.FitLogDensity
    @test prob isa InferenceAdapters.UnconstrainedLogDensity
    @test LogDensityProblems.dimension(prob) == 2
    @test LogDensityProblems.capabilities(prob) ==
        LogDensityProblems.LogDensityOrder{0}()

    # Both transforms are `exp`, whose log Jacobian is `z`.
    target(z) = logdensity(plain, exp.(z)) + sum(z)
    z = [0.2, -0.4]
    @test LogDensityProblems.logdensity(prob, z) ≈ target(z)
    @test logdensity(prob, Float32.(z)) ≈ target(z) rtol = 1.0e-5
    @test ForwardDiff.gradient(z -> logdensity(prob, z), z) ≈
        ForwardDiff.gradient(target, z)
    @test to_unconstrained(prob) == to_unconstrained(plain) ≈ [log(2.0), 0.0]
    @test_throws DimensionMismatch LogDensityProblems.logdensity(prob, [0.0])
end

@testitem "a point too far out for the transform has no density" setup = [
    Fits,
] begin
    using InferenceAdapters: uncertain
    using Bijectors

    delay = uncertain(Gamma(2.0, 1.0))
    prob = to_logdensity(delay, [1.0, 2.0]; unconstrained = true)
    # `exp` overflows to `Inf` or underflows to zero in one parameter.
    for z in ([800.0, 0.0], [-800.0, 0.0], [0.0, 800.0], [0.0, -800.0])
        @test logdensity(prob, z) == -Inf
    end
    # It is never `NaN` or high, whatever the family.
    for d in (Gamma(2.0, 1.0), LogNormal(0.5, 0.6), NegativeBinomial(2.0, 0.5))
        prob = to_logdensity(uncertain(d), [1, 2]; unconstrained = true)
        for z in ([1.0, 800.0], [1.0, -800.0], [800.0, 1.0], [-800.0, -800.0])
            @test logdensity(prob, z) < -1.0e4
        end
    end
end

@testitem "from_inference reads values on the scale of the problem" setup = [
    Fits,
] begin
    using Bijectors, Optim

    pair(d) = [d.shape, d.scale]
    for unconstrained in (false, true)
        prob = to_logdensity(two_leaf, data; unconstrained)
        own_scale(x) = unconstrained ? log.(x) : x
        @test pair(from_inference(prob, own_scale([1.4, 0.7]))) ≈ [1.4, 0.7]
        @test_throws DimensionMismatch from_inference(prob, [1.0])
        # An optimiser of the problem gives values to pass straight back.
        result = Optim.optimize(
            z -> -logdensity(prob, z), own_scale([2.0, 1.0]), NelderMead()
        )
        best = Optim.minimizer(result)
        @test own_scale(pair(from_inference(prob, best))) ≈ best
    end
end

@testitem "an optimiser finds the mode of the unconstrained problem" setup = [
    Fits, OptimFit,
] begin
    fitted = optim_fit(leaf, data)
    @test fitted isa Leaf
    @test fitted.scale == leaf.scale
    prob = to_logdensity(leaf, data; unconstrained = true)
    score(z) = logdensity(prob, [z])
    @test central_difference(score, log(fitted.shape)) ≈ 0.0 atol = 1.0e-3

    # Under a prior this wide the mode is the maximum of the likelihood.
    fitted = optim_fit(Leaf(2.0, 1.0, LogNormal(0.0, 100.0)), data)
    @test central_difference(s -> loglik(s, 1.0), fitted.shape) ≈ 0.0 atol =
        1.0e-2
end

@testitem "draws on the unconstrained scale are read with their problem" setup =
    [Fits] begin
    using InferenceAdapters: uncertain
    using Bijectors

    template = uncertain(Gamma(2.0, 1.0))
    prob = to_logdensity(template, [1.0, 2.0]; unconstrained = true)
    z = [0.7 -0.2 0.1; -0.1 0.3 0.4]
    natural = exp.(z)
    expected = [Gamma(a, b) for (a, b) in eachcol(natural)]
    for draws in (z, collect.(eachcol(z)))
        fitted = from_inference(prob, draws; each = true)
        @test params.(fitted) == params.(expected)
        @test mean(from_inference(prob, draws)) ≈ mean(mean.(expected))
        @test params(from_inference(prob, draws, median)) ==
            Tuple(median(natural; dims = 2))
        @test to_parameters(prob, draws).theta ≈ natural[2, :]
    end
    @test vec(to_chain(prob, z)[:alpha]) ≈ natural[1, :]
    @test to_parameter_distribution(prob, z).normal ≈
        to_parameter_distribution(template, natural).normal

    # A problem on the natural scale reads its draws as they are.
    plain = to_logdensity(template, [1.0, 2.0])
    @test params.(from_inference(plain, natural; each = true)) ==
        params.(expected)

    # Without the problem they would be impossible laws.
    refused = "`alpha` is -0.2, outside its range"
    @test_throws refused from_inference(template, z)
    @test_throws refused to_parameters(template, z)

    # A chain is always on the natural scale, whatever the problem.
    chain = to_chain(template, natural)
    for prob in (plain, prob)
        @test from_inference(prob, chain; each = true) ==
            from_inference(template, chain; each = true)
        @test from_inference(prob, chain, mean) ==
            from_inference(template, chain, mean)
        @test to_parameter_distribution(prob, chain).normal ==
            to_parameter_distribution(template, chain).normal
        @test to_parameters(prob, chain) == to_parameters(template, chain)
    end
end

@testitem "values with no density are not read as a fit" setup = [
    Fits, OptimFit,
] begin
    using ComposedDistributions: sequential
    using InferenceAdapters: uncertain

    # An optimiser stays where it starts when a record is impossible.
    law = uncertain(Gamma(2.0, 1.0))
    @test_throws ["not a fit", "record 2, -2.0", "Gamma(2.0, 1.0)"] optim_fit(
        law, [1.0, -2.0, 3.0]
    )
    prob = to_logdensity(law, data)
    @test from_inference(prob, [3.0, 1.5]) == Gamma(3.0, 1.5)
    @test_throws ["`theta` cannot be -1.0", "prior"] from_inference(
        prob, [2.0, -1.0]
    )
    narrow = uncertain(law, :alpha => Uniform(1.0, 3.0))
    @test_throws "`alpha` cannot be 4.0" from_inference(
        to_logdensity(narrow, data), [4.0, 1.0]
    )
    @test_throws "do not make a law" from_inference(
        to_logdensity(uncertain(Uniform(0.0, 9.0)), data), [5.0, 1.0]
    )
    @test_throws "`loglik` or the extra prior" from_inference(
        to_logdensity(law, data; loglik = (d, y) -> -Inf), [2.0, 1.0]
    )
    # A `NaN` in the data gives no fit either.
    @test_throws ["is `NaN` at", "record 2, NaN"] from_inference(
        to_logdensity(law, [1.0, NaN]), [2.0, 1.0]
    )
    # One number is not a list of records.
    @test_throws "the data have no density under Gamma" from_inference(
        to_logdensity(law, -2.0), [2.0, 1.0]
    )
    tree = uncertain(
        sequential(:a => Gamma(2.0, 1.0), :b => Gamma(2.0, 1.0))
    )
    records = [(a = 1.0, b = 2.0), (a = 1.0, b = -2.0)]
    @test_throws ["record 2", "b = -2.0"] from_inference(
        to_logdensity(tree, records), [2.0, 1.0, 2.0, 1.0]
    )
end

# InferenceAdapters x ConvolvedDistributions: the fit protocol for a plain
# `Convolved` (sum of independent components) and `Difference` (`X - Y`).

@testitem "the ConvolvedDistributions extension loads" begin
    using InferenceAdapters, ConvolvedDistributions
    ext = Base.get_extension(
        InferenceAdapters, :InferenceAdaptersConvolvedDistributionsExt
    )
    @test ext isa Module
end

@testitem "Convolved rows are the components' rows, prefixed by position" begin
    using InferenceAdapters, ConvolvedDistributions, Distributions
    d = convolved(Gamma(2.0, 1.5), LogNormal(0.5, 0.4))
    rows = parameter_rows(d)
    @test [row.name for row in rows] ==
        [
        Symbol("c1.alpha"), Symbol("c1.theta"), Symbol("c2.mu"),
        Symbol("c2.sigma"),
    ]
    @test [row.value for row in rows] == [2.0, 1.5, 0.5, 0.4]
    @test all(row -> row.prior isa Distribution, rows)
    @test InferenceAdapters._flat_length(d) == 4
end

@testitem "Convolved reconstruct_rows rebuilds each component and keeps the solver" begin
    using InferenceAdapters, ConvolvedDistributions, Distributions
    d = convolved(
        Gamma(2.0, 1.5), LogNormal(0.5, 0.4); method = NumericSolver()
    )
    x = [3.0, 1.0, 0.2, 0.7]
    rebuilt = InferenceAdapters.reconstruct_rows(d, x)
    @test rebuilt isa ConvolvedDistributions.Convolved
    @test rebuilt.components[1] == Gamma(3.0, 1.0)
    @test rebuilt.components[2] == LogNormal(0.2, 0.7)
    @test rebuilt.method isa NumericSolver
    @test_throws DimensionMismatch InferenceAdapters.reconstruct_rows(
        d, x[1:3]
    )
end

@testitem "Convolved with three components and a repeated family keeps names distinct" begin
    using InferenceAdapters, ConvolvedDistributions, Distributions
    d = convolved(Gamma(2.0, 1.0), Gamma(3.0, 0.5), Exponential(2.0))
    names = [row.name for row in parameter_rows(d)]
    @test length(unique(names)) == length(names) == 5
    @test Symbol("c3.theta") in names
    rebuilt = InferenceAdapters.reconstruct_rows(
        d, [2.5, 1.0, 3.5, 0.6, 1.8]
    )
    @test rebuilt.components[3] == Exponential(1.8)
end

@testitem "Difference rows are prefixed x and y, and reconstruct_rows rebuilds both" begin
    using InferenceAdapters, ConvolvedDistributions, Distributions
    d = difference(Gamma(2.0, 1.5), Gamma(3.0, 0.5))
    rows = parameter_rows(d)
    @test [row.name for row in rows] ==
        [
        Symbol("x.alpha"), Symbol("x.theta"), Symbol("y.alpha"),
        Symbol("y.theta"),
    ]
    rebuilt = InferenceAdapters.reconstruct_rows(d, [2.2, 1.4, 3.3, 0.4])
    @test rebuilt isa ConvolvedDistributions.Difference
    @test rebuilt.x == Gamma(2.2, 1.4)
    @test rebuilt.y == Gamma(3.3, 0.4)
end

@testitem "Convolved inside a Difference nests the prefixes" begin
    using InferenceAdapters, ConvolvedDistributions, Distributions
    inner = convolved(Gamma(2.0, 1.0), Gamma(3.0, 0.5))
    d = difference(inner, Gamma(2.0, 1.0))
    names = [row.name for row in parameter_rows(d)]
    @test Symbol("x.c1.alpha") in names
    @test Symbol("x.c2.theta") in names
    @test Symbol("y.alpha") in names
    rebuilt = InferenceAdapters.reconstruct_rows(d, fill(1.5, 6))
    @test rebuilt.x isa ConvolvedDistributions.Convolved
end

@testitem "a Convolved fits end to end: log density is finite and an optimiser improves it" begin
    using InferenceAdapters, ConvolvedDistributions, Distributions
    using InferenceAdapters: from_inference, to_logdensity, uncertain
    using Bijectors, Optim, Random, LogDensityProblems

    truth = convolved(Gamma(3.0, 1.0), Gamma(2.0, 0.5))
    data = rand(Random.Xoshiro(3), truth, 300)
    template = uncertain(convolved(Gamma(2.0, 1.2), Gamma(2.0, 0.7)))

    prob = to_logdensity(template, data; unconstrained = true)
    z0 = InferenceAdapters.to_unconstrained(prob)
    @test length(z0) == 4
    f(z) = -LogDensityProblems.logdensity(prob, z)
    @test isfinite(f(z0))

    res = Optim.optimize(f, z0, NelderMead(), Optim.Options(iterations = 400))
    @test f(Optim.minimizer(res)) < f(z0)
    fitted = from_inference(prob, Optim.minimizer(res))
    @test fitted isa ConvolvedDistributions.Convolved
    @test Distributions.mean(fitted) ≈ Distributions.mean(truth) rtol = 0.2
end

@testitem "a shared component is one parameter set across nesting levels" begin
    using InferenceAdapters, ConvolvedDistributions
    using ComposedDistributions, Distributions
    inc = shared(:inc, LogNormal(1.6, 0.5))
    si = convolved(Gamma(2.0, 2.0), difference(inc, inc))
    rows = parameter_rows(si)
    names = [row.name for row in rows]
    @test names == [
        Symbol("c1.alpha"), Symbol("c1.theta"), Symbol("inc.mu"), Symbol(
            "inc.sigma"
        ),
    ]
    @test InferenceAdapters._flat_length(si) == 4

    rebuilt = InferenceAdapters.reconstruct_rows(si, [2.5, 1.5, 1.2, 0.4])
    @test rebuilt.components[1] == Gamma(2.5, 1.5)
    diff = rebuilt.components[2]
    @test diff.x == diff.y
    @test diff.x == shared(:inc, LogNormal(1.2, 0.4))
    @test_throws DimensionMismatch InferenceAdapters.reconstruct_rows(
        si, [2.5, 1.5, 1.2]
    )
end

@testitem "two different tags are two parameter sets, an untagged repeat is not merged" begin
    using InferenceAdapters, ConvolvedDistributions
    using ComposedDistributions, Distributions
    a = shared(:a, Gamma(2.0, 1.0))
    b = shared(:b, Gamma(3.0, 0.5))
    d = convolved(a, b, a)
    names = [row.name for row in parameter_rows(d)]
    @test names == [
        Symbol("a.alpha"), Symbol("a.theta"), Symbol("b.alpha"),
        Symbol("b.theta"),
    ]
    plain = convolved(Gamma(2.0, 1.0), Gamma(2.0, 1.0))
    @test length(parameter_rows(plain)) == 4
    rebuilt = InferenceAdapters.reconstruct_rows(d, [2.5, 1.2, 3.5, 0.6])
    @test rebuilt.components[1] == rebuilt.components[3]
    @test rebuilt.components[2] == shared(:b, Gamma(3.5, 0.6))
end

@testitem "a serial interval with a shared incubation fits end to end" begin
    using InferenceAdapters, ConvolvedDistributions
    using InferenceAdapters: to_logdensity
    using ComposedDistributions, Distributions
    using Bijectors, Optim, Random, LogDensityProblems

    truth_inc = Normal(2.0, 0.7)
    truth = convolved(Normal(1.0, 0.5), difference(truth_inc, truth_inc))
    data = rand(Random.Xoshiro(5), truth, 20)
    inc = shared(:inc, Normal(1.5, 1.0))
    template = InferenceAdapters.uncertain(
        convolved(Normal(0.5, 0.8), difference(inc, inc))
    )

    prob = to_logdensity(template, data; unconstrained = true)
    @test LogDensityProblems.dimension(prob) == 4
    z0 = InferenceAdapters.to_unconstrained(prob)
    f(z) = -LogDensityProblems.logdensity(prob, z)
    res = Optim.optimize(f, z0, NelderMead(), Optim.Options(iterations = 15))
    @test f(Optim.minimizer(res)) < f(z0)
    fitted = InferenceAdapters.from_inference(
        prob, Optim.minimizer(res)
    )
    @test fitted.components[2].x == fitted.components[2].y
end

@testitem "a shared tag that names a position, or two laws, is refused" begin
    using ConvolvedDistributions, Distributions
    using ComposedDistributions: shared
    using InferenceAdapters: from_inference, to_logdensity, uncertain

    # The second component is already called `c2`.
    clash = convolved(shared(:c2, Gamma(2.0, 1.0)), Gamma(5.0, 3.0))
    @test_throws "more than once: c2.alpha" to_logdensity(
        uncertain(clash), [1.0]
    )
    draws = reshape([2.0, 1.0, 5.0, 3.0], 4, 1)
    @test_throws "more than once: c2.alpha" from_inference(
        uncertain(clash), draws
    )

    laws = (Gamma(2.0, 1.0), Gamma(3.0, 1.0), LogNormal(5.0, 3.0))
    for other in laws[2:3]
        two = convolved(shared(:a, laws[1]), shared(:a, other))
        @test_throws "`a` is on two different" to_logdensity(
            uncertain(two), [1.0]
        )
    end
    # Built twice, but the same law.
    twice = convolved(shared(:a, Gamma(2.0, 1.0)), shared(:a, Gamma(2.0, 1.0)))
    @test length(to_logdensity(uncertain(twice), [1.0]).slots) == 2
end

@testitem "a compound law is fitted through its count and its terms" begin
    using ConvolvedDistributions, Distributions
    using InferenceAdapters: from_inference, reconstruct_rows,
        to_logdensity, uncertain

    d = compound(NegativeBinomial(2.0, 0.3), Poisson(1.5))
    @test [row.name for row in parameter_rows(d)] ==
        [Symbol("count.r"), Symbol("count.p"), Symbol("summand.lambda")]
    rebuilt = reconstruct_rows(d, [1.2, 0.4, 2.5])
    @test rebuilt.count == NegativeBinomial(1.2, 0.4)
    @test rebuilt.summand == Poisson(2.5)
    @test rebuilt.method == d.method
    fitted = from_inference(
        to_logdensity(uncertain(d), [3, 0]), [1.2, 0.4, 2.5]
    )
    @test fitted.count == rebuilt.count && fitted.summand == rebuilt.summand
end

@testitem "records scored in one pass match one call for each" begin
    using CensoredDistributions, Distributions
    using ConvolvedDistributions
    using ConvolvedDistributions: Convolved
    using InferenceAdapters: logdensity, to_logdensity, uncertain

    each(d, data) = sum(x -> logpdf(d, x), data)
    delay = Gamma(2.0, 1.5)
    laws = (
        compound(Poisson(4.0), Poisson(2.0)),
        compound(NegativeBinomial(2.0, 0.3), NegativeBinomial(1.5, 0.4)),
        convolved(Normal(0.5, 0.8), Normal(0.4, 0.6)),
        convolved(delay, LogNormal(0.5, 0.4)),
        double_interval_censored(delay, Uniform(0, 1); interval = 1.0),
    )
    # Zeros and repeats out of order, too few repeats to count, and one record.
    batches = ([7, 0, 3, 7, 0, 7, 3, 0], [4, 0, 9, 4], [2])
    for d in laws, batch in batches
        data = d isa Convolved ? batch .+ 0.5 : batch
        @test InferenceAdapters._one_pass(d)
        x = [row.value for row in parameter_rows(d)] .* 0.9
        free = uncertain(d)
        @test logdensity(to_logdensity(free, data), x) ≈
            logdensity(to_logdensity(free, data; loglik = each), x)
    end
    # A record with no probability still gives a score of -Inf.
    impossible = to_logdensity(uncertain(laws[1]), [3, -1, 3, 3])
    @test logdensity(impossible, [4.0, 2.0]) == -Inf
    none = to_logdensity(uncertain(laws[1]), Int[])
    @test logdensity(none, [4.0, 2.0]) isa Real
end

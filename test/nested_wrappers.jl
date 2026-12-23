# A law inside a modifier, a censoring window or a convolution keeps the rows
# and the extra prior it has on its own.

@testsnippet NestedFixture begin
    using DistributionsInference, Distributions
    using CensoredDistributions, ConvolvedDistributions, ModifiedDistributions
    using ComposedDistributions: pool, shared, uncertain
    using DistributionsInference: estimated_rows, logdensity, reconstruct_rows,
        to_logdensity
    row_names(d) = [row.name for row in estimated_rows(d)]
end

@testitem "a pooled parameter is kept inside another law" setup = [
    NestedFixture,
] begin
    population = uncertain(LogNormal(0.0, 1.0); mu = Normal(0.0, 1.0))
    x = [0.3, 1.5]
    data = [1.0, 2.0]
    member = Gamma(1.5, 1.0)
    centred_prior = logpdf(Normal(), 0.3) + logpdf(LogNormal(0.3, 1.0), 1.5)
    for (noncentred, second) in ((false, :alpha), (true, Symbol("alpha.z")))
        alpha = pool(:g, population; noncentred)
        leaf = uncertain(Gamma(2.0, 1.0); alpha)
        for wrap in (
                identity, d -> affine(d; scale = 2.0), d -> thin(d, 0.5),
                d -> weight(d, 2.0),
                d -> truncated(d; upper = 9.0),
                d -> interval_censored(d, 1.0),
                d -> interval_censored(affine(d; scale = 2.0), 1.0),
            )
            d = wrap(leaf)
            @test row_names(d) == [Symbol("g.mu"), second]
            prob = to_logdensity(d, data)
            noncentred && (@test isfinite(logdensity(prob, x)); continue)
            @test logdensity(prob, x) ≈
                centred_prior + sum(logpdf.(wrap(member), data))
        end
    end
end

@testitem "a pooled parameter is kept inside a convolution" setup = [
    NestedFixture,
] begin
    population = uncertain(LogNormal(0.0, 1.0); mu = Normal(0.0, 1.0))
    alpha = pool(:g, population; noncentred = false)
    leaf = uncertain(Gamma(2.0, 1.0); alpha)
    centred_prior = logpdf(Normal(), 0.3) + logpdf(LogNormal(0.3, 1.0), 1.5)
    data = [1.0, 2.0]

    other = Exponential(2.0)
    d = convolved(other, leaf)
    @test row_names(d) == [
        Symbol("c1.theta"), Symbol("c2.g.mu"),
        Symbol("c2.alpha"),
    ]
    theta_prior = first(estimated_rows(d)).prior
    @test logdensity(to_logdensity(d, data), [0.7, 0.3, 1.5]) ≈
        centred_prior + logpdf(theta_prior, 0.7) +
        sum(logpdf.(convolved(Exponential(0.7), Gamma(1.5, 1.0)), data))

    # A repeated tag is one parameter set, so its population counts once.
    twice = convolved(shared(:s, leaf), shared(:s, leaf))
    @test row_names(twice) == [Symbol("s.g.mu"), Symbol("s.alpha")]
    member = shared(:s, Gamma(1.5, 1.0))
    @test logdensity(to_logdensity(twice, data), [0.3, 1.5]) ≈
        centred_prior + sum(logpdf.(convolved(member, member), data))
end

@testitem "crossed Uniform bounds give -Inf inside another law" setup = [
    NestedFixture,
] begin
    uniform = Uniform(0.0, 5.0)
    for d in (
            uniform, affine(uniform; scale = 2.0), shared(:u, uniform),
            truncated(uniform; upper = 4.0), interval_censored(uniform, 1.0),
            primary_censored(uniform, Uniform(0, 1)),
        )
        @test logdensity(to_logdensity(d, [2.0]), [3.0, 1.0]) == -Inf
    end
    d = convolved(uniform, Exponential(1.0))
    @test logdensity(to_logdensity(d, [4.0]), [3.0, 1.0, 2.0]) == -Inf
end

@testitem "an uncertain chain is fitted on its total time" setup = [
    NestedFixture,
] begin
    using ComposedDistributions: sequential
    using ForwardDiff

    chain(shape) = sequential(:a => shape, :b => LogNormal(0.5, 0.4))
    prior = LogNormal(0.0, 1.0)
    data = [2.0, 3.0]
    for wrap in (
            d -> truncated(d; upper = 10.0), d -> interval_censored(d, 1.0),
            d -> primary_censored(d, Uniform(0, 1)),
            d -> double_interval_censored(
                d, Uniform(0, 1); interval = 1.0, upper = 10.0
            ),
        )
        d = wrap(chain(uncertain(Gamma(2.0, 1.0); alpha = prior)))
        @test row_names(d) == [Symbol("a.alpha")]
        prob = to_logdensity(d, data)
        @test logdensity(prob, [2.5]) ≈
            logpdf(prior, 2.5) +
            sum(logpdf.(wrap(chain(Gamma(2.5, 1.0))), data))
        slope = ForwardDiff.gradient(x -> logdensity(prob, x), [2.5])
        step = 1.0e-5
        rise = logdensity(prob, [2.5 + step]) - logdensity(prob, [2.5 - step])
        @test only(slope) ≈ rise / (2 * step) rtol = 1.0e-5
    end
end

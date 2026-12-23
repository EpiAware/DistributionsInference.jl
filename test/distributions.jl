# The fit protocol of the standard `Distributions` families: a row for each
# field, spelt in Latin, with a default prior.

@testitem "each family has a row for each parameter" setup = [Fits] begin
    positive, real = (0.0, Inf), (-Inf, Inf)
    for (d, names, supports) in (
            (Normal(1.0, 2.0), [:mu, :sigma], [real, positive]),
            (LogNormal(0.5, 0.4), [:mu, :sigma], [real, positive]),
            (Gamma(2.0, 1.5), [:alpha, :theta], [positive, positive]),
            (Weibull(1.5, 2.0), [:alpha, :theta], [positive, positive]),
            (Exponential(2.0), [:theta], [positive]),
            (Beta(2.0, 3.0), [:alpha, :beta], [positive, positive]),
            (NegativeBinomial(3.0, 0.4), [:r, :p], [positive, (0.0, 1.0)]),
            (Poisson(4.0), [:lambda], [positive]),
            (Uniform(0.0, 1.0), [:a, :b], [real, real]),
            (NegBin(1.5, 0.5), [:R, :k], [positive, positive]),
        )
        @testset "$(nameof(typeof(d)))" begin
            rows = parameter_rows(d)
            x = collect(Float64, params(d))
            @test names_of(rows) == names
            @test values_of(rows) == x
            @test [r.support for r in rows] == supports
            @test all(r -> r.prior isa Distribution, rows)
            @test _flat_length(d) == length(rows)

            @test @inferred(reconstruct_rows(d, x)) == d
            shifted = reconstruct_rows(d, x .* 1.1)
            @test collect(params(shifted)) == x .* 1.1
            @test_throws DimensionMismatch reconstruct_rows(d, [x; 1.0])
            # A proposal can round a positive parameter to zero, which must
            # not throw.
            edge = reconstruct_rows(d, [0.0; x[2:end]])
            @test edge isa typeof(d)
            @test collect(params(edge)) == [0.0; x[2:end]]
        end
    end
    # The default follows the parameter, not the family.
    priors = [r.prior for r in parameter_rows(NegativeBinomial(3.0, 0.4))]
    @test priors[1] isa Truncated
    @test priors[2] == Uniform(0, 1)

    # A family with no rows of its own takes the support of the law.
    fallback = only(DistributionsInference._distribution_rows(Chisq(3.0)))
    @test (fallback.name, fallback.support) == (:nu, positive)
end

@testitem "with_priors wraps a law and reads back the law" setup = [
    Fits,
] begin
    using DynamicPPL, ForwardDiff, Random, Wren

    law, custom = Gamma(2.0, 1.0), LogNormal(log(5.0), 0.05)
    template = with_priors(law; priors = Dict(:alpha => custom))
    @test template isa DistributionsInference.WithPriors
    @test [r.prior for r in parameter_rows(template)] ==
        [custom, parameter_rows(law)[2].prior]
    @test reconstruct_rows(template, [3.0, 1.5]) === Gamma(3.0, 1.5)

    # Every route scores the override.
    x = [2.4, 1.1]
    prob = to_logdensity(template, data)
    plain = to_logdensity(law, data)
    change = logpdf(custom, 2.4) - logpdf(parameter_rows(law)[1].prior, 2.4)
    @test logdensity(prob, x) - logdensity(plain, x) ≈ change
    model = DynamicPPL.condition(
        to_turing(template, data), @varname(d.alpha) => x[1],
        @varname(d.theta) => x[2]
    )
    @test DynamicPPL.logjoint(model, DynamicPPL.VarInfo(model)) ≈
        logdensity(prob, x)

    chain = Wren.nuts(
        Xoshiro(1), to_wren(template, data), 20, 1;
        adtype = Wren.AutoForwardDiff(), progress = false
    )
    draws = to_parameters(template, chain)
    @test from_inference(template, chain, mean) ==
        Gamma(mean(draws.alpha), mean(draws.theta))
    @test from_inference(template, chain; each = true) isa Vector{<:Gamma}

    unknown = Dict(:shape => LogNormal(0.0, 1.0))
    @test_throws ["ArgumentError", "shape", "alpha"] with_priors(
        law; priors = unknown
    )
    @test_throws ArgumentError with_priors(
        law; default = DistributionsInference.default_prior
    )
end

@testitem "NegBin is the negative binomial in its mean and dispersion" begin
    using Distributions, Random

    d = NegBin(1.5, 0.5)
    ref = NegativeBinomial(0.5, 0.5 / (0.5 + 1.5))
    @test mean(d) == 1.5
    @test var(d) ≈ var(ref)
    @test logpdf.(d, 0:8) ≈ logpdf.(ref, 0:8)
    @test cdf.(d, 0:8) ≈ cdf.(ref, 0:8)
    @test (minimum(d), maximum(d)) == (0, Inf)
    @test_throws DomainError NegBin(-1.0, 0.5)
    @test_throws DomainError NegBin(1.0, 0.0)
    @test mean(rand(Xoshiro(1), d, 20_000)) ≈ 1.5 rtol = 0.1
    # A proposal on the end of the range has no density, and does not throw.
    edge = DistributionsInference.reconstruct_rows(d, [1.0, 0.0])
    @test !isfinite(logpdf(edge, 1))
end

@testitem "a NegBin is fitted to counts" setup = [Fits, OptimFit] begin
    using DynamicPPL, Random, Wren

    counts = rand(Xoshiro(7), NegBin(1.8, 0.6), 2000)
    fitted = optim_fit(NegBin(1.0, 1.0), counts; method = NelderMead())
    @test fitted isa NegBin
    @test fitted.R ≈ 1.8 rtol = 0.15
    @test fitted.k ≈ 0.6 rtol = 0.3

    template, few, x = NegBin(1.5, 0.8), [0, 1, 3, 0, 2, 5], [1.7, 0.9]
    expected = logdensity(to_logdensity(template, few), x)
    model = DynamicPPL.condition(
        to_turing(template, few), @varname(d.R) => x[1], @varname(d.k) => x[2]
    )
    @test DynamicPPL.logjoint(model, DynamicPPL.VarInfo(model)) ≈ expected
    θ = Wren.VarNamedTuple(Dict(Wren.@vn(θ) => (R = x[1], k = x[2])))
    @test Wren.logjoint(to_wren(template, few), θ) ≈ expected
end

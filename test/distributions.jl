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

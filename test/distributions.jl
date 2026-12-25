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
            (InverseGaussian(4.0, 2.0), [:mu, :lambda], [positive, positive]),
            (Frechet(2.0, 1.0), [:alpha, :theta], [positive, positive]),
            (Logistic(1.0, 2.0), [:mu, :theta], [real, positive]),
            (Geometric(0.4), [:p], [(0.0, 1.0)]),
            (
                GeneralizedPareto(1.0, 2.0, 0.1), [:mu, :sigma, :xi],
                [real, positive, real],
            ),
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
end

@testitem "a parameter that has to be an integer is fixed" setup = [Fits] begin
    for (d, x, fitted) in (
            (Binomial(10, 0.3), [0.4], Binomial(10, 0.4)),
            (Erlang(3, 2.0), [1.5], Erlang(3, 1.5)),
        )
        @test length(estimated_rows(d)) == _flat_length(d) == 1
        @test @inferred(reconstruct_rows(d, x)) == fitted
        @test_throws DimensionMismatch reconstruct_rows(d, [3.0, 0.4])
    end
    # A real parameter is estimated, also when it is given as an integer.
    for d in (Gamma(2, 1), Gamma{Int}(2, 1), LogLogistic(5, 1), Geometric(1))
        n = length(params(d))
        @test length(estimated_rows(d)) == _flat_length(d) == n
        x = fill(0.5, n)
        @test collect(params(@inferred(reconstruct_rows(d, x)))) == x
    end
    prob = to_logdensity(Binomial(10, 0.3), [2, 4])
    @test logdensity(prob, [0.4]) ≈ sum(logpdf.(Binomial(10, 0.4), [2, 4]))
end

@testitem "a law needs a known range for each parameter" setup = [Fits] begin
    @test_throws ["ArgumentError", "mu", "param_supports"] parameter_rows(
        VonMises(0.0, 1.0)
    )
    @test_throws ["ArgumentError", "param_supports"] parameter_rows(
        MixtureModel([Normal(0.0, 1.0), Normal(3.0, 1.0)])
    )
end

@testitem "with_priors wraps a law and reads back the law" setup = [
    Fits,
] begin
    using DynamicPPL, ForwardDiff, Random, Wren

    law, custom = Gamma(2.0, 1.0), LogNormal(log(5.0), 0.05)
    template = with_priors(law; alpha = custom)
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

    @test_throws ["ArgumentError", "shape", "alpha"] with_priors(
        law; shape = LogNormal(0.0, 1.0)
    )
    @test_throws ArgumentError with_priors(
        law; default = DistributionsInference.default_prior
    )
end

@testitem "with_priors holds a parameter with a prior of nothing" setup = [
    Fits,
] begin
    using Bijectors, DynamicPPL, ForwardDiff, Random, Wren

    law = Gamma(2.0, 1.0)
    template = with_priors(law; alpha = nothing)
    @test names_of(estimated_rows(template)) == [:theta]
    @test first(parameter_rows(template)).prior === nothing
    @test reconstruct_rows(template, [1.5]) === Gamma(2.0, 1.5)
    @test_throws DimensionMismatch reconstruct_rows(template, [3.0, 1.5])

    # Every route scores the one parameter that is left.
    prior = parameter_rows(law)[2].prior
    expected = logpdf(prior, 1.5) + sum(logpdf.(Gamma(2.0, 1.5), data))
    prob = to_logdensity(template, data)
    @test LogDensityProblems.dimension(prob) == 1
    @test logdensity(prob, [1.5]) ≈ expected
    @test length(
        to_unconstrained(to_logdensity(template, data; unconstrained = true))
    ) == 1
    turing = DynamicPPL.LogDensityFunction(to_turing(template, data))
    @test LogDensityProblems.dimension(turing) == 1
    @test LogDensityProblems.logdensity(turing, [1.5]) ≈ expected
    θ = (theta = 1.5,)
    @test Wren.logjoint(
        to_wren(template, data), Wren.VarNamedTuple(Dict(Wren.@vn(θ) => θ))
    ) ≈ expected

    chain = Wren.nuts(
        Xoshiro(1), to_wren(template, data), 20, 1;
        adtype = Wren.AutoForwardDiff(), progress = false
    )
    @test keys(to_parameters(template, chain)) == (:theta,)
    @test from_inference(template, chain, mean).α == 2.0

    # Nothing is left to estimate.
    @test_throws ArgumentError to_logdensity(
        with_priors(law; alpha = nothing, theta = nothing), data
    )
    # A row that is already fixed stays so.
    leaf = GammaLeaf(2.0, 1.0, LogNormal(0.0, 1.0))
    @test names_of(
        estimated_rows(with_priors(leaf; scale = nothing))
    ) == [:shape]
    # A row vector follows the same rule.
    rows = with_priors(
        collect(parameter_rows(law)); alpha = nothing
    )
    @test names_of(estimated_rows(rows)) == [:theta]
    @test values_of(reconstruct_rows(rows, [1.5])) == [2.0, 1.5]
end

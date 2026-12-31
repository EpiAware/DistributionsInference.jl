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
    prob = to_logdensity(
        InferenceAdapters.uncertain(Binomial(10, 0.3)), [2, 4]
    )
    @test logdensity(prob, [0.4]) ≈ sum(logpdf.(Binomial(10, 0.4), [2, 4]))
end

@testitem "a parameter with no known range needs a prior of its own" setup = [
    Fits,
] begin
    using InferenceAdapters: uncertain

    @test_throws ["`mu` is not known", "param_supports"] uncertain(
        VonMises(0.0, 1.0)
    )
    law = uncertain(VonMises(0.0, 1.0), :mu => Normal())
    prob = to_logdensity(law, [0.1, 0.4])
    @test logdensity(prob, [0.3]) ≈
        logpdf(Normal(), 0.3) + sum(logpdf.(VonMises(0.3, 1.0), [0.1, 0.4]))

    # A type that is not a distribution says that its values are parameters.
    struct Pair2{A, B}
        a::A
        b::B
    end
    Distributions.params(d::Pair2) = (d.a, d.b)
    Distributions.logpdf(d::Pair2, x::Real) = logpdf(Gamma(d.a, d.b), x)
    @test_throws "no `parameter_rows`" uncertain(
        Pair2(2.0, 1.0), :a => Gamma()
    )
    InferenceAdapters.param_supports(::Pair2) = ((0.0, Inf), (0.0, Inf))
    law = uncertain(Pair2(2.0, 1.0), :a => Gamma())
    @test law isa InferenceAdapters.Uncertain
    @test reconstruct_rows(law, [3.0]) == Pair2(3.0, 1.0)
end

@testitem "a law whose parameters are not its fields" setup = [Fits] begin
    using InferenceAdapters: param_names, param_supports, uncertain

    struct Mean{T} <: ContinuousUnivariateDistribution
        total::T
        n::Int
    end
    Distributions.params(d::Mean) = (d.total / d.n, 1.0)
    @test param_names(Mean(4.0, 2)) == (:param_1, :param_2)
    @test param_supports(Mean(4.0, 2)) == (nothing, nothing)
    # Its type alone has no values to start from.
    @test_throws "as in `uncertain(Mean(...); ...)`" uncertain(
        Mean, :param_1 => Normal()
    )
end

@testitem "a law inside another keeps what is around it" setup = [Fits] begin
    using ComposedDistributions: from_event
    using InferenceAdapters: uncertain
    using ModifiedDistributions: affine, thin, thin_factors

    for wrap in (
            d -> 2 * d + 1.0, d -> censored(d; upper = 3.0),
            d -> censored(d, 0.5, 3.0), d -> from_event(:onset, d),
        )
        law = uncertain(wrap(Gamma(2.0, 1.0)), :alpha => Exponential())
        @test string(reconstruct_rows(law, [3.0])) ==
            string(wrap(Gamma(3.0, 1.0)))
    end
    for wrap in (d -> 2 * d + 1.0, d -> censored(d; upper = 3.0))
        prob = to_logdensity(
            uncertain(
                wrap(Gamma(2.0, 1.0)), :alpha => Exponential()
            ), [1.5, 3.0]
        )
        @test logdensity(prob, [3.0]) ≈ logpdf(Exponential(), 3.0) +
            sum(logpdf.(wrap(Gamma(3.0, 1.0)), [1.5, 3.0]))
    end

    # The chance of a thinned delay is a parameter like the others.
    once = uncertain(thin(Gamma(2.0, 1.0), 0.3), :thin => Beta(2.0, 2.0))
    @test names_of(estimated_rows(once)) == [:thin]
    @test thin_factors(reconstruct_rows(once, [0.6])) == (0.6,)
    twice = affine(thin(thin(Gamma(2.0, 1.0), 0.3), 0.5); scale = 2.0)
    every = uncertain(twice)
    x = [2.0, 1.0, 2.5, 0.1, 0.6, 0.7]
    @test thin_factors(reconstruct_rows(every, x)) == (0.6, 0.7)
    inner = uncertain(twice, :thin_2 => Beta(2.0, 2.0))
    @test thin_factors(reconstruct_rows(inner, [0.9])) == (0.5, 0.9)
end

@testitem "a law with a prior for each unknown is fitted by every route" setup =
    [Fits] begin
    using Bijectors, DynamicPPL, ForwardDiff, Random, Wren
    using InferenceAdapters: Uncertain, uncertain

    shape_law, scale_law = LogNormal(log(5.0), 0.05), Exponential(2.0)
    both = uncertain(Gamma, :alpha => shape_law, :theta => scale_law)
    one = uncertain(Gamma(2.0, 1.0), :theta => scale_law)
    @test both isa Uncertain && one isa Uncertain
    @test names_of(estimated_rows(one)) == [:theta]
    @test first(parameter_rows(one)).prior === nothing
    @test @inferred(reconstruct_rows(both, [3.0, 1.5])) === Gamma(3.0, 1.5)
    @test @inferred(reconstruct_rows(one, [1.5])) === Gamma(2.0, 1.5)
    @test_throws DimensionMismatch reconstruct_rows(one, [3.0, 1.5])

    both_values = Wren.@vnt begin
        θ.alpha := 2.4
        θ.theta := 1.1
    end
    one_value = Wren.@vnt begin
        θ.theta := 1.1
    end
    for (template, x, values, law, prior) in (
            (
                both, [2.4, 1.1], both_values, Gamma(2.4, 1.1),
                logpdf(shape_law, 2.4),
            ),
            (one, [1.1], one_value, Gamma(2.0, 1.1), 0.0),
        )
        expected = prior + logpdf(scale_law, 1.1) + sum(logpdf.(law, data))
        prob = to_logdensity(template, data)
        @test @inferred(logdensity(prob, x)) ≈ expected
        free = to_logdensity(template, data; unconstrained = true)
        @test length(to_unconstrained(free)) == length(x)
        turing = DynamicPPL.LogDensityFunction(to_turing(template, data))
        @test LogDensityProblems.logdensity(turing, x) ≈ expected
        @test Wren.logjoint(to_wren(template, data), values) ≈ expected

        chain = Wren.nuts(
            Xoshiro(1), to_wren(template, data), 20, 1;
            adtype = Wren.AutoForwardDiff(), progress = false
        )
        draws = to_parameters(template, chain)
        @test collect(keys(draws)) == names_of(estimated_rows(template))
        fitted = from_inference(template, chain, mean)
        @test fitted.θ ≈ mean(draws.theta)
        @test from_inference(template, chain; each = true) isa Vector{<:Gamma}
    end
    @test from_inference(one, [0.5 0.7], mean).α == 2.0

    # A law on its own is known, wherever it is given.
    known = "uncertain(Gamma(2.0, 1.0))"
    for call in (
            () -> to_logdensity(Gamma(2.0, 1.0), data),
            () -> to_logdensity(Gamma(2.0, 1.0), data; priors = false),
            () -> to_turing(Gamma(2.0, 1.0)), () -> to_wren(Gamma(2.0, 1.0)),
            () -> from_inference(Gamma(2.0, 1.0), [2.0 2.1; 1.0 1.1]),
            () -> to_parameters(Gamma(2.0, 1.0), [2.0 2.1; 1.0 1.1]),
        )
        @test_throws ["nothing to fit", known] call()
    end
end

@testitem "a law with unknown parameters is a distribution" setup = [
    Fits,
] begin
    using InferenceAdapters: @uncertain, Uncertain, uncertain_specs
    using Random

    prior = LogNormal(0.7, 0.2)
    d = @uncertain Gamma(alpha ~ prior, theta = 1.5)
    @test d isa ContinuousUnivariateDistribution
    @test @uncertain(Poisson(lambda ~ prior)) isa DiscreteUnivariateDistribution
    @test uncertain_specs(d) == (; alpha = prior)
    @test uncertain_specs(Gamma(2.0, 1.0)) === nothing
    @test (minimum(d), maximum(d), insupport(d, 1.0)) == (0.0, Inf, true)
    @test d == @uncertain Gamma(alpha ~ prior, 1.5)
    @test hash(d) == hash(@uncertain Gamma(alpha ~ prior, 1.5))
    @test d != @uncertain Gamma(alpha ~ prior, 1.0)

    # A draw draws the parameter first, and one may be unknown inside a prior.
    draws = rand(Xoshiro(1), d, 20_000)
    @test mean(draws) ≈ mean(prior) * 1.5 rtol = 0.03
    nested = @uncertain Gamma(alpha ~ LogNormal(mu ~ Normal(), 0.2), 1.5)
    @test rand(nested) isa Float64

    for f in (logpdf, pdf, cdf, ccdf, logcdf, logccdf, quantile)
        @test_throws ["`$f` needs a value", "`alpha` is unknown"] f(d, 0.5)
    end
    for f in (mean, var, std)
        @test_throws "`$f` needs a value" f(d)
    end

    # What needs a distribution function goes inside.
    for cut in (
            d -> truncated(d; upper = 9.0), d -> truncated(d; lower = 0.5),
            d -> truncated(d, 0.5, 9.0), d -> censored(d; upper = 9.0),
            d -> censored(d; lower = 0.5), d -> censored(d, 0.5, 9.0),
        )
        @test cut(d) isa Uncertain
        @test typeof(cut(d).template) == typeof(cut(Gamma(2.0, 1.5)))
        @test uncertain_specs(cut(d)) == (; alpha = prior)
    end
    @test occursin(", :alpha => $prior)", string(truncated(d; upper = 9.0)))

    # A function that builds a law takes `~` too.
    capped(theta; upper) = truncated(Exponential(theta); upper)
    made = @uncertain capped(theta ~ prior; upper = 3.0)
    @test uncertain_specs(made) == (; theta = prior)
    @test made.template == truncated(Exponential(mean(prior)); upper = 3.0)
end

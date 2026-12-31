# The fit protocol of a censored delay from CensoredDistributions, and of a
# truncated law: the rows of the delay, which is censored again on rebuilding.

@testsnippet Censored begin
    using CensoredDistributions
    using CensoredDistributions: double_interval_censored, get_dist,
        interval_censored, primary_censored
end

@testitem "a censored delay has the rows of the delay" setup = [
    Fits, Censored,
] begin
    using InferenceAdapters: uncertain
    unit = Uniform(0, 1)
    x = [3.0, 1.5]
    for wrap in (
            d -> primary_censored(d, Uniform(0, 2)),
            d -> interval_censored(d, 0.5),
            d -> interval_censored(d, [0.0, 1.0, 3.0, 6.0]),
            d -> double_interval_censored(d, unit; interval = 1.0),
            d -> double_interval_censored(
                d, unit; interval = 1.0, upper = 10.0
            ),
            d -> truncated(d, 0.0, 8.0),
            d -> truncated(primary_censored(d, unit); upper = 8.0),
        )
        d, expected = wrap(Gamma(2.0, 1.0)), wrap(Gamma(3.0, 1.5))
        rows = parameter_rows(d)
        @test names_of(rows) == [:alpha, :theta]
        @test values_of(rows) == [2.0, 1.0]
        @test all(r -> r.prior isa Distribution, rows)
        @test _flat_length(d) == 2

        rebuilt = reconstruct_rows(d, x)
        @test typeof(rebuilt) == typeof(expected)
        times = [0.5, 1.0, 4.0]
        @test logpdf.(rebuilt, times) ≈ logpdf.(expected, times)
        @test_throws DimensionMismatch reconstruct_rows(d, [1.0])
        data = [1.0, 2.0]
        @test logdensity(to_logdensity(uncertain(d), data), x) ≈
            sum(logpdf(r.prior, v) for (r, v) in zip(rows, x)) +
            sum(logpdf.(expected, data))
    end
end

@testitem "an estimated primary event is refused" setup = [
    Fits, Censored,
] begin
    using ComposedDistributions: uncertain

    event = uncertain(Uniform(0.0, 1.0), :b => LogNormal(0.0, 1.0))
    d = primary_censored(Gamma(2.0, 1.0), event)
    @test_throws "keep the primary event fixed" reconstruct_rows(d, [2.0, 1.0])
end

@testitem "a censored delay is fitted, alone and in a tree" setup = [
    Fits, Censored, OptimFit,
] begin
    using ComposedDistributions: event, sequential, uncertain
    using Random

    # Censored data find the mean well, but the shape and scale trade off.
    truth = Gamma(2.5, 1.2)
    censor(d) = double_interval_censored(d, Uniform(0, 1); interval = 1.0)
    data = rand(Xoshiro(3), censor(truth), 600)
    fitted = optim_fit(
        InferenceAdapters.uncertain(censor(Gamma(2.0, 1.0))), data
    )
    @test mean(get_dist(get_dist(fitted))) ≈ mean(truth) atol = 0.5

    tree(d) = sequential(:a => d, :b => LogNormal(0.8, 0.4))
    leaf = uncertain(
        interval_censored(Gamma(2.0, 1.0), 1.0),
        :alpha => LogNormal(log(2.0), 0.3), :theta => LogNormal(0.0, 0.3)
    )
    @test _flat_length(tree(leaf)) == 2
    data = [
        rand(Xoshiro(i), tree(interval_censored(truth, 1.0))) for i in 1:400
    ]
    fitted = optim_fit(tree(leaf), data)
    @test mean(get_dist(event(fitted, :a))) ≈ mean(truth) atol = 0.5
end

@testitem "a vector of censored delays has a gradient" setup = [
    Fits, Censored,
] begin
    using ForwardDiff

    law(x) = double_interval_censored(
        Gamma(x[1], x[2]), Uniform(0, 1); interval = 1.0
    )
    days, x = [1.0, 2.0, 5.0], [2.0, 1.0]
    @test ForwardDiff.gradient(x -> sum(logpdf(law(x), days)), x) ≈
        ForwardDiff.gradient(x -> sum(y -> logpdf(law(x), y), days), x)
end

# DistributionsInference x CensoredDistributions:
# `parameter_rows`/`reconstruct_rows` for a STANDALONE censored delay. A
# censoring wrapper delegates to the delay it censors, so the delay's rows are
# the wrapper's rows and `reconstruct_rows` rebuilds the delay and censors it
# again in the same way. Truncation (a Distributions type) delegates the same
# way in core.

@testsnippet CensoredFixture begin
    using DistributionsInference, Distributions, CensoredDistributions
    using CensoredDistributions: primary_censored, interval_censored,
        double_interval_censored, get_dist, get_primary_event, interval_width
    import DistributionsInference: reconstruct_rows
end

@testitem "CensoredDistributions extension loads" setup = [
    CensoredFixture,
] begin
    @test Base.get_extension(
        DistributionsInference,
        :DistributionsInferenceCensoredDistributionsExt
    ) !== nothing
end

@testitem "parameter_rows: a censoring wrapper reports the delay's rows" setup =
    [CensoredFixture] begin
    for d in (
            primary_censored(Gamma(2.0, 1.0), Uniform(0, 1)),
            interval_censored(Gamma(2.0, 1.0), 1.0),
            double_interval_censored(
                Gamma(2.0, 1.0), Uniform(0, 1); interval = 1.0
            ),
            truncated(Gamma(2.0, 1.0), 0.0, 8.0),
            truncated(
                primary_censored(Gamma(2.0, 1.0), Uniform(0, 1)); upper = 8.0
            ),
        )
        rows = parameter_rows(d)
        @test [row.name for row in rows] == [:alpha, :theta]
        @test [row.value for row in rows] == [2.0, 1.0]
        @test all(row -> row.prior !== nothing, rows)
        @test DistributionsInference._flat_length(d) == 2
    end
end

@testitem "reconstruct_rows: rebuilds the delay and keeps the censoring" setup = [
    CensoredFixture,
] begin
    x = [3.0, 2.0]

    p = reconstruct_rows(primary_censored(Gamma(2.0, 1.0), Uniform(0, 2)), x)
    @test p isa CensoredDistributions.PrimaryCensored
    @test get_dist(p) == Gamma(3.0, 2.0)
    @test get_primary_event(p) == Uniform(0, 2)

    i = reconstruct_rows(interval_censored(Gamma(2.0, 1.0), 0.5), x)
    @test get_dist(i) == Gamma(3.0, 2.0)
    @test interval_width(i) == 0.5

    interval = interval_censored(Gamma(2.0, 1.0), [0.0, 1.0, 3.0, 6.0])
    b = reconstruct_rows(interval, x)
    @test support(b) == [0.0, 1.0, 3.0, 6.0]

    t = reconstruct_rows(truncated(Gamma(2.0, 1.0), 0.0, 8.0), x)
    @test t.untruncated == Gamma(3.0, 2.0)
    @test (t.lower, t.upper) == (0.0, 8.0)

    # Nested wrappers resolve by recursion.
    d = double_interval_censored(
        Gamma(2.0, 1.0), Uniform(0, 1); interval = 1.0
    )
    @test reconstruct_rows(d, [2.0, 1.0]) == d
    @test_throws DimensionMismatch reconstruct_rows(d, [1.0])
end

@testitem "reconstruct_rows: a truncated censored delay keeps both layers" setup =
    [CensoredFixture] begin
    law(d) = truncated(primary_censored(d, Uniform(0, 1)); upper = 8.0)
    rebuilt = reconstruct_rows(law(Gamma(2.0, 1.0)), [3.0, 1.5])
    @test logpdf(rebuilt, 2.0) ≈ logpdf(law(Gamma(3.0, 1.5)), 2.0)
end

@testitem "a double interval censored delay with truncation is scored" setup =
    [CensoredFixture] begin
    law(d) = double_interval_censored(
        d, Uniform(0, 1); interval = 1.0, upper = 10.0
    )
    d = law(Gamma(2.0, 1.0))
    x = [3.0, 1.5]
    @test reconstruct_rows(d, x) == law(Gamma(3.0, 1.5))
    data = [1.0, 2.0]
    prob = DistributionsInference.to_logdensity(d, data)
    priors = [row.prior for row in parameter_rows(d)]
    @test DistributionsInference.logdensity(prob, x) ≈
        sum(logpdf.(priors, x)) + sum(logpdf.(law(Gamma(3.0, 1.5)), data))
end

@testitem "an estimated primary event is refused" setup = [
    CensoredFixture,
] begin
    using ComposedDistributions: uncertain
    event = uncertain(Uniform(0.0, 1.0); b = LogNormal(0.0, 1.0))
    d = primary_censored(Gamma(2.0, 1.0), event)
    @test_throws "keep the primary event fixed" reconstruct_rows(d, [2.0, 1.0])
end

@testitem "end-to-end: a double-interval-censored Gamma is fitted by an unconstrained Optim fit" setup = [CensoredFixture, OptimFit] begin
    using Random
    truth = double_interval_censored(
        Gamma(2.5, 1.2), Uniform(0, 1); interval = 1.0
    )
    template = double_interval_censored(
        Gamma(2.0, 1.0), Uniform(0, 1); interval = 1.0
    )
    data = rand(Xoshiro(3), truth, 600)
    fitted = optim_fit(template, data)
    fitted_gamma = get_dist(get_dist(fitted))
    # The mean is well identified by interval-censored data; the shape and
    # scale trade off, so check the product.
    @test abs(mean(fitted_gamma) - mean(Gamma(2.5, 1.2))) < 0.5
end

@testitem "end-to-end: a censored leaf inside a composed tree is fitted" setup =
    [CensoredFixture, OptimFit] begin
    using Random, ComposedDistributions
    using ComposedDistributions: sequential, uncertain, event
    mk(a, t) = sequential(
        :a => uncertain(
            interval_censored(Gamma(a, t), 1.0);
            alpha = LogNormal(log(2.0), 0.3), theta = LogNormal(0.0, 0.3)
        ),
        :b => LogNormal(0.8, 0.4)
    )
    truth = sequential(
        :a => interval_censored(Gamma(2.5, 1.2), 1.0), :b => LogNormal(0.8, 0.4)
    )
    data = [rand(Xoshiro(i), truth) for i in 1:400]
    template = mk(2.0, 1.0)
    @test DistributionsInference._flat_length(template) == 2
    fitted = optim_fit(template, data)
    fitted_a = get_dist(event(fitted, :a))
    @test abs(mean(fitted_a) - mean(Gamma(2.5, 1.2))) < 0.5
end

@testitem "a vector of censored delays has a gradient" setup = [
    CensoredFixture,
] begin
    using ForwardDiff

    law(x) = double_interval_censored(
        Gamma(x[1], x[2]), Uniform(0, 1); interval = 1.0
    )
    days = [1.0, 2.0, 5.0]
    x = [2.0, 1.0]
    @test ForwardDiff.gradient(z -> sum(logpdf(law(z), days)), x) ≈
        ForwardDiff.gradient(z -> sum(y -> logpdf(law(z), y), days), x)
end

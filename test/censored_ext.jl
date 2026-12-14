# DistributionsInference x CensoredDistributions: `parameter_rows`/`reconstruct`
# for a STANDALONE censored delay. A censoring wrapper delegates to the delay it
# censors, so the delay's rows are the wrapper's rows and `reconstruct` rebuilds
# the delay and censors it again in the same way. Truncation (a Distributions
# type) delegates the same way in core.

@testsnippet CensoredFixture begin
    using DistributionsInference, Distributions, CensoredDistributions
    using CensoredDistributions: primary_censored, interval_censored,
        double_interval_censored, get_dist, get_primary_event, boundaries
    import DistributionsInference: reconstruct
end

@testitem "CensoredDistributions extension loads" setup = [CensoredFixture] begin
    @test Base.get_extension(
        DistributionsInference,
        :DistributionsInferenceCensoredDistributionsExt
    ) !== nothing
end

@testitem "parameter_rows: a censoring wrapper reports the delay's rows" setup = [CensoredFixture] begin
    for d in (
            primary_censored(Gamma(2.0, 1.0), Uniform(0, 1)),
            interval_censored(Gamma(2.0, 1.0), 1.0),
            double_interval_censored(
                Gamma(2.0, 1.0); primary_event = Uniform(0, 1), interval = 1.0
            ),
            truncated(Gamma(2.0, 1.0), 0.0, 8.0),
        )
        rows = parameter_rows(d)
        @test [row.name for row in rows] == [:alpha, :theta]
        @test [row.value for row in rows] == [2.0, 1.0]
        @test all(row -> row.prior !== nothing, rows)
        @test DistributionsInference.flat_dimension(d) == 2
    end
end

@testitem "reconstruct: rebuilds the delay and keeps the censoring" setup = [CensoredFixture] begin
    x = [3.0, 2.0]

    p = reconstruct(primary_censored(Gamma(2.0, 1.0), Uniform(0, 2)), x)
    @test p isa CensoredDistributions.PrimaryCensored
    @test get_dist(p) == Gamma(3.0, 2.0)
    @test get_primary_event(p) == Uniform(0, 2)

    i = reconstruct(interval_censored(Gamma(2.0, 1.0), 0.5), x)
    @test get_dist(i) == Gamma(3.0, 2.0)
    @test boundaries(i) == 0.5

    b = reconstruct(interval_censored(Gamma(2.0, 1.0), [0.0, 1.0, 3.0, 6.0]), x)
    @test boundaries(b) == [0.0, 1.0, 3.0, 6.0]

    t = reconstruct(truncated(Gamma(2.0, 1.0), 0.0, 8.0), x)
    @test t.untruncated == Gamma(3.0, 2.0)
    @test (t.lower, t.upper) == (0.0, 8.0)

    # Nested wrappers resolve by recursion.
    d = double_interval_censored(
        Gamma(2.0, 1.0); primary_event = Uniform(0, 1), interval = 1.0
    )
    @test reconstruct(d, [2.0, 1.0]) == d
    @test_throws DimensionMismatch reconstruct(d, [1.0])
end

@testitem "end-to-end: a double-interval-censored Gamma is fitted by optimise_distribution" setup = [CensoredFixture] begin
    using Random, Optim, Bijectors
    truth = double_interval_censored(
        Gamma(2.5, 1.2); primary_event = Uniform(0, 1), interval = 1.0
    )
    template = double_interval_censored(
        Gamma(2.0, 1.0); primary_event = Uniform(0, 1), interval = 1.0
    )
    data = rand(Xoshiro(3), truth, 600)
    fitted = optimise_distribution(template, data, LBFGS())
    fitted_gamma = get_dist(get_dist(fitted))
    # The mean is well identified by interval-censored data; the shape and
    # scale trade off, so check the product.
    @test abs(mean(fitted_gamma) - mean(Gamma(2.5, 1.2))) < 0.5
end

@testitem "end-to-end: a censored leaf inside a composed tree is fitted" setup = [CensoredFixture] begin
    using Random, Optim, Bijectors, ComposedDistributions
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
    @test DistributionsInference.flat_dimension(template) == 2
    fitted = optimise_distribution(template, data, LBFGS())
    fitted_a = get_dist(event(fitted, :a))
    @test abs(mean(fitted_a) - mean(Gamma(2.5, 1.2))) < 0.5
end

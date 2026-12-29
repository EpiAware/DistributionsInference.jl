# The fit protocol of a law built by `reparameterise`, in its own parameters.

@testitem "a reparameterised law has a row for each of its parameters" setup = [
    Fits,
] begin
    using ReparameterisedDistributions

    positive = (0.0, Inf)
    for (d, names, supports) in (
            (
                reparameterise(NegativeBinomial; mean = 1.5, dispersion = 0.5),
                [:dispersion, :mean], [positive, positive],
            ),
            (
                reparameterise(Gamma; mean = 4.0, sd = 2.0), [:mean, :sd],
                [positive, positive],
            ),
            (
                reparameterise(Beta; mean = 0.4, sd = 0.1), [:mean, :sd],
                [(0.0, 1.0), positive],
            ),
        )
        rows = parameter_rows(d)
        x = collect(Float64, params(d))
        @test names_of(rows) == names
        @test values_of(rows) == x
        @test [r.support for r in rows] == supports
        @test all(r -> r.prior isa Distribution, rows)
        @test _flat_length(d) == length(rows)

        rebuilt = @inferred reconstruct_rows(d, 1.1 .* x)
        @test typeof(rebuilt) == typeof(d)
        @test collect(params(rebuilt)) == 1.1 .* x
        @test_throws DimensionMismatch reconstruct_rows(d, x[1:1])
    end

    # A proposal on the end of the range has no density, and does not throw.
    d = reparameterise(NegativeBinomial; mean = 1.5, dispersion = 0.5)
    @test !isfinite(logpdf(reconstruct_rows(d, [0.0, 1.0]), 1))
end

@testitem "a negative binomial is fitted in its mean and dispersion" setup = [
    Fits, OptimFit,
] begin
    using InferenceAdapters: uncertain
    using DynamicPPL, Random, ReparameterisedDistributions, Wren

    negbin(mean, dispersion) =
        reparameterise(NegativeBinomial; mean, dispersion)
    counts = rand(Xoshiro(7), negbin(1.8, 0.6), 2000)
    fitted = optim_fit(
        uncertain(negbin(1.0, 1.0)), counts; method = NelderMead()
    )
    @test typeof(fitted) == typeof(negbin(1.0, 1.0))
    @test params(fitted)[1] ≈ 0.6 rtol = 0.3
    @test params(fitted)[2] ≈ 1.8 rtol = 0.15

    template = uncertain(negbin(1.5, 0.8))
    few, x = [0, 1, 3, 0, 2, 5], [0.9, 1.7]
    prob = to_logdensity(template, few)
    expected = logdensity(prob, x)
    priors = [r.prior for r in parameter_rows(template)]
    @test expected ≈
        sum(logpdf.(priors, x)) + sum(logpdf.(negbin(1.7, 0.9), few))
    model = DynamicPPL.condition(
        to_turing(template, few), @varname(d.dispersion) => x[1],
        @varname(d.mean) => x[2]
    )
    @test DynamicPPL.logjoint(model, DynamicPPL.VarInfo(model)) ≈ expected
    values = Wren.@vnt begin
        θ.dispersion := x[1]
        θ.mean := x[2]
    end
    @test Wren.logjoint(to_wren(template, few), values) ≈ expected
end

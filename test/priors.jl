# `default_prior` chooses a prior from the range of a parameter.

@testitem "default_prior follows the range of the parameter" setup = [
    Fits,
] begin
    using InferenceAdapters: default_prior

    # The name plays no part: `:shape` is given a range it usually lacks.
    default(value, support) =
        default_prior(row(:shape, value, nothing, support))
    @test default(0.5, (0.0, 1.0)) == Uniform(0, 1)
    @test default(-3.0, (-Inf, Inf)) == Normal(-3.0, 3.0)
    @test default(2.0, (0.0, Inf)) == truncated(Normal(2.0, 2.0); lower = 0)
    @test default(0.5, (0.0, Inf)) == truncated(Normal(0.5, 1.0); lower = 0)
    @test extrema(default(2.0, (1.0, 5.0))) == (1.0, 5.0)
    @test extrema(default(-2.0, (-Inf, 0.0))) == (-Inf, 0.0)

    # Each value of an array has its own.
    @test default([2.0, 0.5], (0.0, Inf)) == product_distribution(
        [default(2.0, (0.0, Inf)), default(0.5, (0.0, Inf))]
    )

    unknown = row(Symbol("onset.param_1"), 2.0, nothing, nothing)
    @test_throws "`onset.param_1` is not known" default_prior(unknown)
end

@testitem "bare rows get the priors that they lack" setup = [Fits] begin
    using InferenceAdapters: uncertain

    attached, custom = LogNormal(0.0, 0.1), LogNormal(log(2.0), 0.05)
    rows = [
        row(:shape, 2.0), row(:scale, 1.0, attached),
        row(:mu, 0.5, nothing, (-Inf, Inf)),
    ]
    priors_of(rows) = [r.prior for r in rows]
    filled = uncertain(rows)
    @test priors_of(filled) == [
        truncated(Normal(2.0, 2.0); lower = 0), attached, Normal(0.5, 1.0),
    ]
    @test keys.(filled) == keys.(rows)
    @test _flat_length(filled) == 3
    @test priors_of(uncertain(rows, :shape => custom, :scale => custom)) ==
        [custom, custom, nothing]
    held = uncertain(filled; scale = 3.0)
    @test names_of(estimated_rows(held)) == [:shape, :mu]
    @test values_of(held)[2] == 3.0
    @test_throws ["no `beta`", "scale"] uncertain(rows, :beta => custom)
    weights = [row(:w, ones(2), Normal())]
    @test_throws "one row" uncertain(weights, (:w, 1) => 0.5)
end

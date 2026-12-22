# DistributionsInference x ModifiedDistributions:
# `parameter_rows`/`reconstruct_rows` for a STANDALONE modifier distribution. A
# modifier delegates to the law it wraps: the native law's rows (estimated under
# default priors) are the modifier's rows, `reconstruct_rows` rebuilds the
# native law and puts the layers back, and a layer's own parameters (a thinning
# factor) are extra fixed rows.

@testsnippet ModifiedFixture begin
    using DistributionsInference, Distributions, ModifiedDistributions
    using ModifiedDistributions: affine, weight, thin, modify, gate
    import DistributionsInference: reconstruct_rows
end

@testitem "ModifiedDistributions extension loads" setup = [
    ModifiedFixture,
] begin
    @test Base.get_extension(
        DistributionsInference,
        :DistributionsInferenceModifiedDistributionsExt
    ) !== nothing
end

@testitem "parameter_rows: a modifier reports and estimates the native law's rows" setup = [ModifiedFixture] begin
    for d in (
            affine(Gamma(2.0, 1.0); scale = 2.0, shift = 1.0),
            weight(Gamma(2.0, 1.0), 5.0),
            gate(Gamma(2.0, 1.0), 1.0, 3.0),
        )
        rows = DistributionsInference.estimated_rows(d)
        @test [row.name for row in rows] == [:alpha, :theta]
        @test [row.value for row in rows] == [2.0, 1.0]
        @test DistributionsInference.flat_dimension(d) == 2
    end
    rows = parameter_rows(modify(LogNormal(1.5, 0.5), 0.2; link = identity))
    @test [row.name for row in rows] == [:mu, :sigma, :effect]
end

@testitem "parameter_rows: thin adds a fixed :thin row after the native rows" setup = [ModifiedFixture] begin
    d = thin(Gamma(2.0, 1.0), 0.3)
    rows = parameter_rows(d)
    @test [row.name for row in rows] == [:alpha, :theta, :thin]
    @test rows[3].value == 0.3
    @test rows[3].support == (0.0, 1.0)
    @test rows[3].prior === nothing
    @test DistributionsInference.flat_dimension(d) == 2
    @test length(DistributionsInference.estimated_rows(d)) == 2
end

@testitem "parameter_rows: nested modifiers peel through and collect extras" setup = [ModifiedFixture] begin
    d = thin(affine(Gamma(2.0, 1.0); scale = 2.0, shift = 1.0), 0.4)
    rows = parameter_rows(d)
    @test [row.name for row in rows] == [:alpha, :theta, :thin]
    @test [row.value for row in rows] == [2.0, 1.0, 0.4]
end

@testitem "parameter_rows: double-thin agrees with the tree-context report (#30)" setup = [ModifiedFixture] begin
    # thin(thin(Gamma(...))): repeated thin factors are named by
    # `ModifiedDistributions.thin_layer_key` (`:thin_1` outermost, `:thin_2`),
    # standalone and inside a composed tree alike.
    using ComposedDistributions: compose, composed_to_table

    d = thin(thin(Gamma(2.0, 1.0), 0.3), 0.5)

    standalone_rows = DistributionsInference.parameter_rows(d)
    @test [row.name for row in standalone_rows] ==
        [:alpha, :theta, :thin_1, :thin_2]
    @test [row.value for row in standalone_rows] == [2.0, 1.0, 0.5, 0.3]

    tbl = composed_to_table(compose((leaf = d,)))
    is_param = tbl.role .== :param
    @test tbl.param[is_param] == [row.name for row in standalone_rows]
    @test tbl.value[is_param] == [row.value for row in standalone_rows]
end

@testitem "reconstruct_rows: rebuilds the native law and keeps every layer" setup = [
    ModifiedFixture,
] begin
    using ModifiedDistributions: get_dist, get_scale, get_shift, get_weight
    using ModifiedDistributions: get_factor
    x = [3.0, 2.0]

    d = affine(Gamma(2.0, 1.0); scale = 2.0, shift = 1.0)
    r = reconstruct_rows(d, x)
    @test get_dist(r) == Gamma(3.0, 2.0)
    @test get_scale(r) == 2.0 && get_shift(r) == 1.0

    w = reconstruct_rows(weight(Gamma(2.0, 1.0), 5.0), x)
    @test get_dist(w) == Gamma(3.0, 2.0) && get_weight(w) == 5.0

    t = reconstruct_rows(
        thin(affine(Gamma(2.0, 1.0); scale = 2.0, shift = 1.0), 0.4), x
    )
    @test get_factor(t) == 0.4
    @test get_scale(get_dist(t)) == 2.0
    @test get_dist(get_dist(t)) == Gamma(3.0, 2.0)

    m = reconstruct_rows(
        modify(LogNormal(1.5, 0.5), 0.2; link = identity), [1.0, 0.4, 0.9]
    )
    @test get_dist(m) == LogNormal(1.0, 0.4)
    @test ModifiedDistributions.get_effect(m) == 0.9

    # An unchanged vector gives back the same law.
    @test reconstruct_rows(d, [2.0, 1.0]) == d
    @test_throws DimensionMismatch reconstruct_rows(d, [1.0])
end

@testitem "end-to-end: a standalone modifier is fitted by an unconstrained Optim fit" setup = [ModifiedFixture, OptimFit] begin
    using Random
    true_shape, true_scale = 3.0, 1.2
    template = affine(Gamma(2.0, 1.0); scale = 1.5, shift = 0.5)
    data = rand(
        Xoshiro(1),
        affine(Gamma(true_shape, true_scale); scale = 1.5, shift = 0.5), 800
    )
    fitted = optim_fit(template, data)
    fitted_gamma = ModifiedDistributions.get_dist(fitted)
    @test abs(shape(fitted_gamma) - true_shape) < 0.6
    @test abs(scale(fitted_gamma) - true_scale) < 0.6
    @test ModifiedDistributions.get_scale(fitted) == 1.5
end

@testitem "a scalar hazard effect is an estimated row and is rebuilt" begin
    using DistributionsInference, ModifiedDistributions, Distributions
    d = modify(Weibull(1.5, 2.0), 0.3)
    rows = parameter_rows(d)
    @test [r.name for r in rows] == [:alpha, :theta, :effect]
    @test all(r -> r.prior isa Distribution, rows)
    rebuilt = DistributionsInference.reconstruct_rows(d, [1.8, 2.2, 0.6])
    @test ModifiedDistributions.get_effect(rebuilt) == 0.6
    @test ModifiedDistributions.get_dist(rebuilt) == Weibull(1.8, 2.2)
end

@testitem "a piecewise effect fits its positive multipliers and fixes its breaks" begin
    using DistributionsInference, ModifiedDistributions, Distributions
    d = modify(
        Weibull(1.5, 2.0),
        piecewise_effect(; breaks = [1.0, 3.0], multipliers = [1.0, 2.0, 0.5])
    )
    rows = parameter_rows(d)
    @test [r.name for r in rows] ==
        [
        :alpha, :theta, :multiplier_1, :multiplier_2, :multiplier_3,
        :breaks_1, :breaks_2,
    ]
    @test [r.prior === nothing for r in rows] ==
        [false, false, false, false, false, true, true]
    rebuilt = DistributionsInference.reconstruct_rows(
        d, [1.8, 2.2, 1.1, 2.5, 0.4]
    )
    @test ModifiedDistributions.get_multipliers(rebuilt) == [1.1, 2.5, 0.4]
    @test ModifiedDistributions.get_breaks(rebuilt) == [1.0, 3.0]
end

@testitem "a gate keeps its window and structural multipliers fixed" begin
    using DistributionsInference, ModifiedDistributions, Distributions
    d = gate(Weibull(1.5, 2.0), 1.0, 3.0)
    rows = parameter_rows(d)
    @test [r.name for r in rows] == [:alpha, :theta, :breaks_1, :breaks_2]
    rebuilt = DistributionsInference.reconstruct_rows(d, [1.8, 2.2])
    @test ModifiedDistributions.get_breaks(rebuilt) == [1.0, 3.0]
    @test ModifiedDistributions.get_multipliers(rebuilt) == [0.0, 1.0, 0.0]
end

@testitem "a per-bin vector effect has one row per bin; a function effect has none" begin
    using DistributionsInference, ModifiedDistributions, Distributions
    d = modify(Poisson(3.0), [0.1, 0.2, 0.3])
    @test [r.name for r in parameter_rows(d)] ==
        [:lambda, :effect_1, :effect_2, :effect_3]
    rebuilt = DistributionsInference.reconstruct_rows(d, [3.5, 0.5, 0.6, 0.7])
    @test ModifiedDistributions.get_effect(rebuilt) == [0.5, 0.6, 0.7]
    callable = modify(Weibull(1.5, 2.0), t -> 0.2)
    @test [r.name for r in parameter_rows(callable)] == [:alpha, :theta]
end

@testitem "two hazard-effect layers are refused with a clear error" begin
    using DistributionsInference, ModifiedDistributions, Distributions
    d = modify(modify(Weibull(1.5, 2.0), 0.3), 0.1)
    err = try
        parameter_rows(d)
    catch e
        e
    end
    @test err isa ArgumentError
    @test occursin("one `Modified` layer", err.msg)
end

@testitem "a hazard effect is fitted end to end" begin
    using DistributionsInference, ModifiedDistributions, Distributions
    using DistributionsInference: to_logdensity
    using Bijectors, Optim, Random, LogDensityProblems
    truth = modify(Weibull(1.6, 2.0), 0.7)
    data = rand(Random.Xoshiro(4), truth, 400)
    prob = to_logdensity(
        modify(Weibull(1.2, 1.5), 0.0), data; unconstrained = true
    )
    z0 = DistributionsInference.to_unconstrained(prob)
    f(z) = -LogDensityProblems.logdensity(prob, z)
    res = Optim.optimize(f, z0, NelderMead(), Optim.Options(iterations = 300))
    @test f(Optim.minimizer(res)) < f(z0)
    fitted = DistributionsInference.from_inference(
        prob, Optim.minimizer(res)
    )
    @test ModifiedDistributions.get_dist(fitted) isa Weibull
end

@testitem "a thinning schedule keeps its layer and reports its rows" begin
    using DistributionsInference, ModifiedDistributions, Distributions
    d = thin(Gamma(2.0, 1.0), [1.0, 3.0], [0.2, 0.5, 0.9])
    rows = parameter_rows(d)
    @test [r.name for r in rows] == [
        :alpha, :theta, :thin_breaks_1, :thin_breaks_2,
        :thin_prob_1, :thin_prob_2, :thin_prob_3,
    ]
    @test [r.value for r in rows[3:end]] == [1.0, 3.0, 0.2, 0.5, 0.9]
    @test all(r -> r.prior === nothing, rows[3:end])
    @test DistributionsInference.flat_dimension(d) == 2
    rebuilt = DistributionsInference.reconstruct_rows(d, [3.0, 1.5])
    @test rebuilt isa ModifiedDistributions.TimeThinned
    @test ModifiedDistributions.get_dist(rebuilt) == Gamma(3.0, 1.5)
    @test ModifiedDistributions.get_prob(rebuilt) ==
        ModifiedDistributions.get_prob(d)
end

@testitem "a tilt keeps its layer and reports its rate" begin
    using DistributionsInference, ModifiedDistributions, Distributions
    d = ModifiedDistributions.Tilted(Gamma(2.0, 1.0), 0.2)
    rows = parameter_rows(d)
    @test [r.name for r in rows] == [:alpha, :theta, :rate]
    @test rows[3].value == 0.2
    @test rows[3].prior === nothing
    rebuilt = DistributionsInference.reconstruct_rows(d, [3.0, 1.5])
    @test rebuilt isa ModifiedDistributions.Tilted
    @test ModifiedDistributions.get_rate(rebuilt) == 0.2
    @test ModifiedDistributions.get_dist(rebuilt) == Gamma(3.0, 1.5)
end

@testitem "two thinning schedules are refused" begin
    using DistributionsInference, ModifiedDistributions, Distributions
    d = thin(thin(Gamma(2.0, 1.0), [1.0], [0.2, 0.5]), [2.0], [0.3, 0.6])
    @test_throws ArgumentError parameter_rows(d)
end

@testitem "every modifier layer survives the rebuild" begin
    using DistributionsInference, Distributions
    using ModifiedDistributions: conditioned_on, cumulative, get_dist,
        series_transform, thin

    x = [3.0, 1.5]
    base, rebuilt = Gamma(2.0, 1.0), Gamma(3.0, 1.5)
    double(series) = 2 .* series
    above_one = t -> t > 1.0
    prob = b -> ccdf(b, 1.0)
    for wrap in (
            cumulative, d -> series_transform(d, double),
            d -> thin(cumulative(d), 0.5),
            d -> conditioned_on(d, above_one; prob = prob, max_tries = 50),
        )
        @test DistributionsInference.reconstruct_rows(wrap(base), x) ==
            wrap(rebuilt)
    end

    # The number was the probability of the event under the old parameters.
    @test_throws "give it as a function of the base law" begin
        DistributionsInference.reconstruct_rows(
            conditioned_on(base, above_one; prob = 0.7), x
        )
    end
end

@testitem "an unknown modifier layer is refused rather than dropped" begin
    using DistributionsInference, Distributions
    using ModifiedDistributions: ModifiedDistributions,
        AbstractModifiedDistribution

    struct UnknownLayer{D} <:
        AbstractModifiedDistribution{Univariate, Continuous}
        dist::D
    end
    ModifiedDistributions.get_dist(d::UnknownLayer) = d.dist

    @test_throws "cannot rebuild a UnknownLayer" begin
        DistributionsInference.reconstruct_rows(
            UnknownLayer(Gamma(2.0, 1.0)), [3.0, 1.5]
        )
    end
end

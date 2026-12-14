# DistributionsInference x ModifiedDistributions: `parameter_rows`/`reconstruct`
# for a STANDALONE modifier distribution. A modifier delegates to the law it
# wraps: the native law's rows (estimated under default priors) are the
# modifier's rows, `reconstruct` rebuilds the native law and puts the layers
# back, and a layer's own parameters (a thinning factor) are extra fixed rows.

@testsnippet ModifiedFixture begin
    using DistributionsInference, Distributions, ModifiedDistributions
    using ModifiedDistributions: affine, weight, thin, modify, gate
    import DistributionsInference: reconstruct
end

@testitem "ModifiedDistributions extension loads" setup = [ModifiedFixture] begin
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
        rows = parameter_rows(d)
        @test [row.name for row in rows] == [:alpha, :theta]
        @test [row.value for row in rows] == [2.0, 1.0]
        @test all(row -> row.prior !== nothing, rows)
        @test DistributionsInference.flat_dimension(d) == 2
    end
    rows = parameter_rows(modify(LogNormal(1.5, 0.5), 0.2; link = identity))
    @test [row.name for row in rows] == [:mu, :sigma]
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

@testitem "reconstruct: rebuilds the native law and keeps every layer" setup = [ModifiedFixture] begin
    using ModifiedDistributions: get_dist, get_scale, get_shift, get_weight, get_factor, get_op
    x = [3.0, 2.0]

    d = affine(Gamma(2.0, 1.0); scale = 2.0, shift = 1.0)
    r = reconstruct(d, x)
    @test get_dist(r) == Gamma(3.0, 2.0)
    @test get_scale(r) == 2.0 && get_shift(r) == 1.0

    w = reconstruct(weight(Gamma(2.0, 1.0), 5.0), x)
    @test get_dist(w) == Gamma(3.0, 2.0) && get_weight(w) == 5.0

    t = reconstruct(thin(affine(Gamma(2.0, 1.0); scale = 2.0, shift = 1.0), 0.4), x)
    @test get_factor(get_op(t)) == 0.4
    @test get_scale(get_dist(t)) == 2.0
    @test get_dist(get_dist(t)) == Gamma(3.0, 2.0)

    m = reconstruct(modify(LogNormal(1.5, 0.5), 0.2; link = identity), [1.0, 0.4])
    @test get_dist(m) == LogNormal(1.0, 0.4)

    # An unchanged vector gives back the same law.
    @test reconstruct(d, [2.0, 1.0]) == d
    @test_throws DimensionMismatch reconstruct(d, [1.0])
end

@testitem "end-to-end: a standalone modifier is fitted by optimise_distribution" setup = [ModifiedFixture] begin
    using Random, Optim, Bijectors
    true_shape, true_scale = 3.0, 1.2
    template = affine(Gamma(2.0, 1.0); scale = 1.5, shift = 0.5)
    data = rand(
        Xoshiro(1), affine(Gamma(true_shape, true_scale); scale = 1.5, shift = 0.5), 800
    )
    fitted = optimise_distribution(template, data, LBFGS())
    fitted_gamma = ModifiedDistributions.get_dist(fitted)
    @test abs(shape(fitted_gamma) - true_shape) < 0.6
    @test abs(scale(fitted_gamma) - true_scale) < 0.6
    @test ModifiedDistributions.get_scale(fitted) == 1.5
end

# `default_prior` chooses a prior from the range of a parameter, and
# `with_priors` takes an override, then the attached prior, then the default.

@testitem "default_prior follows the range of the parameter" setup = [
    Fits,
] begin
    using DistributionsInference: default_prior

    # The name plays no part: `:shape` is given a range it usually lacks.
    default(value, support) =
        default_prior(row(:shape, value, nothing, support))
    @test default(0.5, (0.0, 1.0)) == Uniform(0, 1)
    @test default(-3.0, (-Inf, Inf)) == Normal(-3.0, 3.0)
    @test default(2.0, (0.0, Inf)) == truncated(Normal(2.0, 2.0); lower = 0)
    @test default(0.5, (0.0, Inf)) == truncated(Normal(0.5, 1.0); lower = 0)
    @test extrema(default(2.0, (1.0, 5.0))) == (1.0, 5.0)
    @test extrema(default(-2.0, (-Inf, 0.0))) == (-Inf, 0.0)

    unknown = row(Symbol("onset.param_1"), 2.0, nothing, nothing)
    @test_throws "`onset.param_1` is not known" default_prior(unknown)
end

@testitem "with_priors takes an override, the attached prior, then a default" setup =
    [Fits] begin
    attached, custom = LogNormal(0.0, 0.1), LogNormal(log(2.0), 0.05)
    rows = [
        row(:shape, 2.0), row(:scale, 1.0, attached),
        row(:mu, 0.5, nothing, (-Inf, Inf)),
    ]
    priors_of(rows) = [r.prior for r in rows]
    without_prior(rows) = [Base.structdiff(r, (; prior = 1)) for r in rows]

    filled = with_priors(rows)
    @test priors_of(filled) == [
        truncated(Normal(2.0, 2.0); lower = 0), attached, Normal(0.5, 1.0),
    ]
    @test without_prior(filled) == without_prior(rows)
    @test _flat_length(filled) == 3

    @test priors_of(with_priors(rows, :shape => custom; scale = custom))[1:2] ==
        [custom, custom]
    @test_throws ["ArgumentError", ":beta", ":scale"] with_priors(
        rows; beta = custom
    )
    priors = Dict(:shape => custom, :scale => custom)
    @test with_priors(rows, priors...) ==
        with_priors(rows; shape = custom, scale = custom)
    @test_throws "with_priors(obj, priors...)" with_priors(rows; priors)
    @test_throws "with_priors(obj, priors...)" with_priors(
        Gamma(2.0, 1.0); priors
    )
    @test_throws "given twice" with_priors(
        rows, :shape => custom; shape = custom
    )
    default = r -> Uniform(0, 10)
    @test priors_of(with_priors(rows; default)) ==
        [Uniform(0, 10), attached, Uniform(0, 10)]
end

@testitem "with_priors can refuse to choose a prior" setup = [Fits] begin
    bare = [row(:shape, 2.0)]
    attached = [row(:shape, 2.0, shape_prior)]
    missing_prior(name) =
        ["ArgumentError", "no prior for $name and no default supplied"]
    @test_throws missing_prior(:shape) with_priors(bare; default = nothing)
    # Only the row that lacks one is named.
    @test_throws missing_prior(:scale) with_priors(
        [attached; row(:scale, 1.0)]; default = nothing
    )
    @test with_priors(bare; shape = shape_prior, default = nothing) == attached
    @test with_priors(attached; default = nothing) == attached
end

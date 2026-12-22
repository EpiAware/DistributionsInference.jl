# Default-prior assembly over the fit protocol: `default_prior`'s per-row
# choice from the range of the parameter, and `with_priors`'s
# override/attached-prior/default precedence (CD#195/DI#20).

@testitem "default_prior: follows the range of the parameter" begin
    using DistributionsInference, Distributions
    using DistributionsInference: default_prior

    # The name plays no part: `:shape` is given a range it usually lacks.
    row(value, support; name = :shape) =
        (; name, value, prior = nothing, support)

    @test default_prior(row(0.5, (0.0, 1.0))) == Uniform(0, 1)
    @test default_prior(row(-3.0, (-Inf, Inf))) == Normal(-3.0, 3.0)
    @test default_prior(row(2.0, (0.0, Inf))) ==
        truncated(Normal(2.0, 2.0); lower = 0)
    @test default_prior(row(0.5, (0.0, Inf))) ==
        truncated(Normal(0.5, 1.0); lower = 0)
    @test extrema(default_prior(row(2.0, (1.0, 5.0)))) == (1.0, 5.0)
    @test extrema(default_prior(row(-2.0, (-Inf, 0.0)))) == (-Inf, 0.0)

    unknown = row(2.0, nothing; name = Symbol("onset.param_1"))
    @test_throws "`onset.param_1` is not known" default_prior(unknown)
end

@testitem "with_priors: override, attached, then default precedence" begin
    using DistributionsInference, Distributions

    rows = [
        (name = :shape, value = 2.0, prior = nothing, support = (0.0, Inf)),
        (
            name = :scale, value = 1.0, prior = LogNormal(0.0, 0.1),
            support = (0.0, Inf),
        ),
        (name = :mu, value = 0.5, prior = nothing, support = (-Inf, Inf)),
    ]

    # No overrides: the attached prior wins for `scale`, the default fires
    # for `shape`/`mu`.
    priored = DistributionsInference.with_priors(rows)
    @test priored[1].prior isa Truncated   # shape: default, positive-by-name
    @test priored[2].prior == LogNormal(0.0, 0.1)   # scale: attached, kept
    @test priored[3].prior isa Normal   # mu: default, location-by-name

    # A `priors` override for `shape` wins over the default.
    custom = LogNormal(log(2.0), 0.05)
    overridden = DistributionsInference.with_priors(
        rows; priors = Dict(:shape => custom)
    )
    @test overridden[1].prior == custom
    # An override also wins over an already-attached prior.
    overridden2 = DistributionsInference.with_priors(
        rows; priors = Dict(:scale => custom)
    )
    @test overridden2[2].prior == custom

    # The rest of each row is untouched (only `prior` changes).
    @test priored[1].name == rows[1].name
    @test priored[1].value == rows[1].value
    @test priored[1].support == rows[1].support

    # The result is directly usable as a fittable object.
    # All now priored.
    @test DistributionsInference._flat_length(priored) == 3
end

@testitem "with_priors: a custom default function is honoured" begin
    using DistributionsInference, Distributions

    rows = [
        (
            name = :shape, value = 2.0, prior = nothing,
            support = (0.0, Inf),
        ),
    ]
    always_flat(row) = Uniform(0, 10)
    priored = DistributionsInference.with_priors(rows; default = always_flat)
    @test priored[1].prior == Uniform(0, 10)
end

@testitem "with_priors: default = nothing refuses to invent a prior" begin
    using DistributionsInference, Distributions

    # `default = nothing` turns off the brms-style heuristic entirely: a row
    # with neither an override nor an attached prior then has no prior to
    # take, and is refused by name rather than filled in silently.
    bare = [
        (
            name = :shape, value = 2.0, prior = nothing,
            support = (0.0, Inf),
        ),
    ]
    err = try
        DistributionsInference.with_priors(bare; default = nothing)
        nothing
    catch caught
        caught
    end
    @test err isa ArgumentError
    @test occursin("no prior for shape and no default supplied", err.msg)

    # The same row set passes once the missing prior arrives from either
    # source, so the refusal is about the missing prior and not about
    # `default = nothing` on its own.
    override = LogNormal(log(2.0), 0.1)
    from_override = DistributionsInference.with_priors(
        bare; priors = Dict(:shape => override), default = nothing
    )
    @test only(from_override).prior == override

    attached = [
        (
            name = :shape, value = 2.0, prior = override,
            support = (0.0, Inf),
        ),
    ]
    from_attached = DistributionsInference.with_priors(
        attached; default = nothing
    )
    @test only(from_attached).prior == override

    # A row set where only some rows lack a prior still fails, naming the one
    # that does — the mixed case a whole-object check would miss.
    mixed = [
        (name = :shape, value = 2.0, prior = override, support = (0.0, Inf)),
        (name = :scale, value = 1.0, prior = nothing, support = (0.0, Inf)),
    ]
    mixed_err = try
        DistributionsInference.with_priors(mixed; default = nothing)
        nothing
    catch caught
        caught
    end
    @test mixed_err isa ArgumentError
    @test occursin("no prior for scale", mixed_err.msg)
end

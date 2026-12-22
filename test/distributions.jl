# The built-in fit protocol for standard `Distributions.jl` families:
# `parameter_rows` names each parameter after the family's own fields (Greek
# spelt in Latin), carries a default prior, and `reconstruct_rows` rebuilds the
# family from a flat vector.

@testsnippet FamilyFixture begin
    using DistributionsInference, Distributions, Random
    import DistributionsInference: reconstruct_rows

    # (distribution, expected names, expected parameter supports)
    families = [
        (Normal(1.0, 2.0), (:mu, :sigma), ((-Inf, Inf), (0.0, Inf))),
        (LogNormal(0.5, 0.4), (:mu, :sigma), ((-Inf, Inf), (0.0, Inf))),
        (Gamma(2.0, 1.5), (:alpha, :theta), ((0.0, Inf), (0.0, Inf))),
        (Weibull(1.5, 2.0), (:alpha, :theta), ((0.0, Inf), (0.0, Inf))),
        (Exponential(2.0), (:theta,), ((0.0, Inf),)),
        (Beta(2.0, 3.0), (:alpha, :beta), ((0.0, Inf), (0.0, Inf))),
        (NegativeBinomial(3.0, 0.4), (:r, :p), ((0.0, Inf), (0.0, 1.0))),
        (Poisson(4.0), (:lambda,), ((0.0, Inf),)),
        (Uniform(0.0, 1.0), (:a, :b), ((-Inf, Inf), (-Inf, Inf))),
    ]
end

@testitem "parameter_rows: field names, values and supports per family" setup =
    [FamilyFixture] begin
    for (d, names, supports) in families
        rows = parameter_rows(d)
        @test Tuple(row.name for row in rows) == names
        @test Tuple(row.value for row in rows) == Distributions.params(d)
        @test Tuple(row.support for row in rows) == supports
    end
end

@testitem "parameter_rows: every parameter is estimated under a default prior" setup = [FamilyFixture] begin
    for (d, _, _) in families
        rows = parameter_rows(d)
        @test all(row -> row.prior !== nothing, rows)
        @test DistributionsInference.flat_dimension(d) == length(rows)
    end
    # The default follows the parameter, not the family.
    rows = parameter_rows(NegativeBinomial(3.0, 0.4))
    @test rows[1].prior isa Truncated
    @test rows[2].prior == Uniform(0, 1)
    @test parameter_rows(Normal(1.0, 2.0))[1].prior isa Normal
end

@testitem "reconstruct_rows: round-trips every family and is type stable" setup = [
    FamilyFixture,
] begin
    using Test
    for (d, _, _) in families
        x = collect(Float64, Distributions.params(d))
        @test reconstruct_rows(d, x) == d
        @test @inferred(reconstruct_rows(d, x)) isa typeof(d)
        shifted = reconstruct_rows(d, x .* 1.1)
        @test Distributions.params(shifted) == Tuple(x .* 1.1)
    end
end

@testitem "reconstruct_rows: a boundary value rebuilds without throwing" setup = [
    FamilyFixture,
] begin
    # Optimiser and sampler proposals can underflow a positive parameter to
    # zero; the rebuild must not throw there.
    for (d, _, _) in families
        x = collect(Float64, Distributions.params(d))
        x[1] = 0.0
        rebuilt = reconstruct_rows(d, x)
        @test rebuilt isa typeof(d)
        @test collect(Distributions.params(rebuilt)) == x
    end
end

@testitem "reconstruct_rows: rejects a flat vector of the wrong length" setup = [
    FamilyFixture,
] begin
    @test_throws DimensionMismatch reconstruct_rows(Gamma(2.0, 1.0), [1.0])
    @test_throws DimensionMismatch reconstruct_rows(
        Exponential(2.0), [1.0, 2.0]
    )
end

@testitem "with_priors: a wrapper overrides a built-in prior and reconstructs the family" setup = [FamilyFixture] begin
    template = with_priors(
        Gamma(2.0, 1.0); priors = Dict(:alpha => LogNormal(0.0, 0.5))
    )
    @test template isa DistributionsInference.WithPriors
    rows = parameter_rows(template)
    @test rows[1].prior == LogNormal(0.0, 0.5)
    @test rows[2].prior == parameter_rows(Gamma(2.0, 1.0))[2].prior
    @test DistributionsInference.flat_dimension(template) == 2
    @test reconstruct_rows(template, [3.0, 1.5]) === Gamma(3.0, 1.5)
end

@testitem "with_priors: the wrapper goes through every verb and reads back a Gamma" setup = [FamilyFixture] begin
    using DistributionsInference: from_inference, to_logdensity
    using LogDensityProblems, FlexiChains
    data = rand(Xoshiro(1), Gamma(2.0, 1.0), 100)
    tight = with_priors(
        Gamma(2.0, 1.0); priors = Dict(:alpha => LogNormal(log(5.0), 0.05))
    )
    loose = Gamma(2.0, 1.0)
    p_tight = to_logdensity(tight, data)
    p_loose = to_logdensity(loose, data)
    # The override changes the prior term, so the same point scores differently.
    @test LogDensityProblems.logdensity(p_tight, [2.0, 1.0]) !=
        LogDensityProblems.logdensity(p_loose, [2.0, 1.0])

    chain = FlexiChains.FlexiChain{Symbol}(
        3, 1,
        Dict{FlexiChains.ParameterOrExtra{<:Symbol}, Matrix}(
            FlexiChains.Parameter(:alpha) => reshape([2.0, 2.2, 2.4], 3, 1),
            FlexiChains.Parameter(:theta) => reshape([1.0, 1.1, 1.2], 3, 1),
        )
    )
    fitted = from_inference(tight, chain, mean)
    @test fitted isa Gamma
    @test fitted.α ≈ 2.2
    @test from_inference(tight, chain; each = true) isa Vector{
        <:Gamma,
    }
end

@testitem "with_priors: refuses an unknown row, a fixed row and a stray default" setup = [FamilyFixture] begin
    err = try
        with_priors(
            Gamma(2.0, 1.0); priors = Dict(:shape => LogNormal(0.0, 1.0))
        )
    catch e
        e
    end
    @test err isa ArgumentError
    @test occursin("shape", err.msg)
    @test occursin("alpha", err.msg)
    @test_throws ArgumentError with_priors(
        Gamma(2.0, 1.0); default = DistributionsInference.default_prior
    )
end

@testitem "a plain Gamma is fittable without hand-written methods" setup = [
    FamilyFixture,
] begin
    using DistributionsInference: to_logdensity
    using LogDensityProblems
    template = Gamma(2.0, 1.0)
    data = rand(Xoshiro(1), Gamma(2.0, 1.0), 200)
    prob = to_logdensity(template, data)
    @test LogDensityProblems.dimension(prob) == 2
    @test isfinite(LogDensityProblems.logdensity(prob, [2.0, 1.0]))
    # The generating parameters score higher than a poor fit.
    @test LogDensityProblems.logdensity(prob, [2.0, 1.0]) >
        LogDensityProblems.logdensity(prob, [8.0, 0.2])
end

@testitem "the rows of an unlisted family fall back to its own support" setup =
    [FamilyFixture] begin
    rows = DistributionsInference._distribution_rows(Chisq(3.0))
    @test only(rows).name == :nu
    @test only(rows).support == (0.0, Inf)
end

@testitem "a Uniform with its bounds out of order has no density" begin
    using DistributionsInference, Distributions, DynamicPPL, Wren
    using DistributionsInference: to_logdensity, to_turing, to_wren

    data = [1.0, 2.0]
    prob = to_logdensity(Uniform(0.0, 3.0), data)
    @test isfinite(DistributionsInference.logdensity(prob, [0.0, 3.0]))
    @test DistributionsInference.logdensity(prob, [2.0, 1.0]) == -Inf

    ldf = DynamicPPL.LogDensityFunction(
        to_turing(Uniform(0.0, 3.0), data)
    )
    @test DynamicPPL.LogDensityProblems.logdensity(ldf, [2.0, 1.0]) == -Inf
    model = to_wren(Uniform(0.0, 3.0), data)
    θ = Wren.VarNamedTuple(Dict(Wren.@vn(θ) => (a = 2.0, b = 1.0)))
    @test Wren.logjoint(model, θ) == -Inf
end

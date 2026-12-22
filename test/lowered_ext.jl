# DistributionsInference x LoweredDistributions: the fit protocol for the
# lowered phase-type objects.

@testsnippet LowFixture begin
    using DistributionsInference, LoweredDistributions, Distributions
    using LoweredDistributions: ctmc
    const LD = LoweredDistributions

    # A two-phase chain that starts in phase 1 and absorbs from phase 2.
    two_phase() = LD.PhaseType([1.0, 0.0], [-2.0 2.0; 0.0 -2.0])

    # Three phases, two possible starts, a skipped transition and two exits.
    three_phase() = LD.PhaseType(
        [0.4, 0.6, 0.0], [-3.0 1.0 1.0; 0.0 -2.0 0.5; 0.0 0.0 -1.0]
    )

    flat(obj) = [row.value for row in parameter_rows(obj)]
end

@testitem "the LoweredDistributions extension loads" begin
    using DistributionsInference, LoweredDistributions
    ext = Base.get_extension(
        DistributionsInference, :DistributionsInferenceLoweredDistributionsExt
    )
    @test ext isa Module
end

@testitem "rate lowerings report one row per rate" setup = [LowFixture] begin
    erlang = lower(Gamma(3.0, 2.0))
    rows = parameter_rows(erlang)
    @test [row.name for row in rows] == [:rate_delay]
    @test [row.value for row in rows] == [0.5]
    coxian = LD.Coxian([1.0, 2.0], [0.4, 0.0])
    @test [row.name for row in parameter_rows(coxian)] == [:rate_1, :rate_2]
    chain = ctmc(
        :well => (:ill => 0.2), :ill => (:well => 0.3, :dead => 0.1)
    )
    rows = parameter_rows(chain)
    @test [row.name for row in rows] ==
        [:rate_well_ill, :rate_ill_well, :rate_ill_dead]
    @test [row.value for row in rows] == [0.2, 0.3, 0.1]
    for obj in (erlang, coxian, chain), row in parameter_rows(obj)
        @test row.support == (0.0, Inf)
        @test row.prior isa Distribution
        @test DistributionsInference.flat_dimension(obj) ==
            length(parameter_rows(obj))
    end
end

@testitem "rate lowerings rebuild from a flat vector" setup = [LowFixture] begin
    chain = ctmc(
        :well => (:ill => 0.2), :ill => (:well => 0.3, :dead => 0.1)
    )
    objs = (lower(Gamma(3.0, 2.0)), LD.Coxian([1.0, 2.0], [0.4, 0.0]), chain)
    for obj in objs
        @test DistributionsInference.reconstruct_rows(obj, flat(obj)) == obj
    end
    rebuilt = DistributionsInference.reconstruct_rows(chain, [0.5, 0.6, 0.7])
    @test LD.parameters(rebuilt).rates == [0.5, 0.6, 0.7]
    @test_throws ArgumentError DistributionsInference.reconstruct_rows(
        chain, [0.5]
    )
end

@testitem "a PhaseType fits weights, rates and exits" setup = [LowFixture] begin
    rows = parameter_rows(three_phase())
    @test [row.name for row in rows] == [
        :alpha_1, :alpha_2, :rate_1_2, :rate_1_3, :rate_2_3,
        :exit_1, :exit_2, :exit_3,
    ]
    @test [row.value for row in rows] ==
        [0.4, 0.6, 1.0, 1.0, 0.5, 1.0, 1.5, 1.0]
    @test all(row -> row.prior isa Distribution, rows)
    # One starting phase has no weight to fit, and an absent transition or exit
    # stays absent.
    @test [row.name for row in parameter_rows(two_phase())] ==
        [:rate_1_2, :exit_2]
end

@testitem "a PhaseType rebuilds its sub-generator" setup = [LowFixture] begin
    for pt in (two_phase(), three_phase())
        rebuilt = DistributionsInference.reconstruct_rows(pt, flat(pt))
        @test rebuilt.α ≈ pt.α
        @test rebuilt.S ≈ pt.S
    end
    rebuilt = DistributionsInference.reconstruct_rows(
        three_phase(), [1.0, 3.0, 2.0, 1.0, 1.5, 0.5, 1.0, 1.0]
    )
    @test rebuilt.α == [0.25, 0.75, 0.0]
    @test rebuilt.S == [-3.5 2.0 1.0; 0.0 -2.5 1.5; 0.0 0.0 -1.0]
    @test_throws DimensionMismatch DistributionsInference.reconstruct_rows(
        three_phase(), [1.0, 2.0]
    )
end

@testitem "a PhaseTypeDist fixes its occurrence" setup = [LowFixture] begin
    d = LD.PhaseTypeDist(two_phase(), 0.8)
    rows = parameter_rows(d)
    @test [row.name for row in rows] == [:rate_1_2, :exit_2, :occurrence]
    @test rows[end].prior === nothing
    @test DistributionsInference.flat_dimension(d) == 2
    rebuilt = DistributionsInference.reconstruct_rows(d, [3.0, 1.5])
    @test rebuilt.occurrence == 0.8
    @test rebuilt.pt.S == [-3.0 3.0; 0.0 -1.5]
    expected = LD.PhaseTypeDist(
        LD.PhaseType([1.0, 0.0], [-3.0 3.0; 0.0 -1.5]), 0.8
    )
    @test logpdf(rebuilt, 1.7) == logpdf(expected, 1.7)
end

@testitem "a PhaseTypeDist is fitted end to end" setup = [LowFixture] begin
    using DistributionsInference: to_logdensity
    using Bijectors, Optim, Random, LogDensityProblems
    rng = Random.Xoshiro(3)
    data = [
        rand(rng, Exponential(1 / 3.0)) + rand(rng, Exponential(1 / 1.5))
            for _ in 1:600
    ]
    template = LD.PhaseTypeDist(two_phase(), 1.0)
    prob = to_logdensity(template, data; unconstrained = true)
    z0 = DistributionsInference.to_unconstrained(prob)
    f(z) = -LogDensityProblems.logdensity(prob, z)
    res = Optim.optimize(f, z0, NelderMead(), Optim.Options(iterations = 400))
    @test f(Optim.minimizer(res)) < f(z0)
    fitted = DistributionsInference.from_inference(
        prob, Optim.minimizer(res)
    )
    @test fitted isa LD.PhaseTypeDist
    rate_12, exit_2 = -fitted.pt.S[1, 1], -fitted.pt.S[2, 2]
    @test sort([rate_12, exit_2]) ≈ [1.5, 3.0] atol = 0.8
end

@testitem "rounding in a sub-generator adds no exit" setup = [LowFixture] begin
    # The first row sums to -2.8e-17 rather than zero.
    pt = LoweredDistributions.PhaseType(
        [1.0, 0.0, 0.0], [-0.3 0.1 0.2; 0.0 -1.0 1.0; 0.0 0.0 -2.0]
    )
    @test !iszero(sum(pt.S[1, :]))
    names = [row.name for row in parameter_rows(pt)]
    @test names == [:rate_1_2, :rate_1_3, :rate_2_3, :exit_3]
end

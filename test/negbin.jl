# `NegBin(R, k)`: a negative binomial in its mean and dispersion, fittable as it
# stands.

@testitem "NegBin is the (r, p) negative binomial in mean and dispersion" begin
    using DistributionsInference, Distributions, Random
    using DistributionsInference: NegBin
    d = NegBin(1.5, 0.5)
    ref = NegativeBinomial(0.5, 0.5 / (0.5 + 1.5))
    @test mean(d) == 1.5
    @test var(d) ≈ var(ref)
    for y in 0:8
        @test logpdf(d, y) ≈ logpdf(ref, y)
        @test cdf(d, y) ≈ cdf(ref, y)
    end
    @test minimum(d) == 0
    @test maximum(d) == Inf
    @test params(d) == (1.5, 0.5)
    @test_throws DomainError NegBin(-1.0, 0.5)
    @test_throws DomainError NegBin(1.0, 0.0)
    draws = rand(Random.Xoshiro(1), d, 20_000)
    @test mean(draws) ≈ 1.5 rtol = 0.1
end

@testitem "NegBin rows are named R and k with positive supports and default priors" begin
    using DistributionsInference, Distributions
    using DistributionsInference: NegBin
    rows = parameter_rows(NegBin(1.0, 0.5))
    @test [r.name for r in rows] == [:R, :k]
    @test [r.value for r in rows] == [1.0, 0.5]
    @test all(r -> r.support == (0.0, Inf), rows)
    @test all(r -> r.prior isa Distribution, rows)
    @test DistributionsInference.flat_dimension(NegBin(1.0, 0.5)) == 2
    rebuilt = DistributionsInference.reconstruct_rows(
        NegBin(1.0, 0.5), [2.0, 3.0]
    )
    @test rebuilt === NegBin(2.0, 3.0)
    @test_throws DimensionMismatch DistributionsInference.reconstruct_rows(
        NegBin(1.0, 0.5), [2.0]
    )
    # A boundary proposal scores as non-finite rather than throwing.
    edge = DistributionsInference.reconstruct_rows(NegBin(1.0, 0.5), [1.0, 0.0])
    @test !isfinite(logpdf(edge, 1))
end

@testitem "NegBin fits offspring counts and reads back a NegBin in R and k" begin
    using DistributionsInference, Distributions, Bijectors, Optim
    using DistributionsInference: NegBin
    using LogDensityProblems, Random
    truth = NegBin(1.8, 0.6)
    counts = rand(Random.Xoshiro(7), truth, 2000)
    template = NegBin(1.0, 1.0)
    prob = distribution_to_logdensity(template, counts; unconstrained = true)
    z0 = DistributionsInference.to_unconstrained(prob)
    f(z) = -LogDensityProblems.logdensity(prob, z)
    res = Optim.optimize(f, z0, NelderMead(), Optim.Options(iterations = 300))
    fitted = DistributionsInference.objective_to_distribution(
        prob, Optim.minimizer(res)
    )
    @test fitted isa NegBin
    @test fitted.R ≈ 1.8 rtol = 0.15
    @test fitted.k ≈ 0.6 rtol = 0.3
end

@testitem "NegBin builds a Turing model and a Wren model whose log-density matches" begin
    using DistributionsInference, Distributions, DynamicPPL, Wren, ForwardDiff
    using DistributionsInference: NegBin
    using LogDensityProblems
    counts = [0, 1, 3, 0, 2, 5, 1, 0, 0, 4]
    template = NegBin(1.5, 0.8)
    prob = distribution_to_logdensity(template, counts)
    x = [1.7, 0.9]
    tm = distribution_to_turing(template, counts)
    cm = DynamicPPL.condition(tm, @varname(d.R) => x[1], @varname(d.k) => x[2])
    @test DynamicPPL.logjoint(cm, DynamicPPL.VarInfo(cm)) ≈
        LogDensityProblems.logdensity(prob, x)
    @test distribution_to_wren(template, counts) !== nothing
end

# `reparameterise(D; ...)` distributions are fittable in their own parameters
# through the ReparameterisedDistributions extension.

@testitem "A reparameterised negative binomial has mean and dispersion rows" begin
    using DistributionsInference, Distributions, ReparameterisedDistributions
    using Random
    d = reparameterise(NegativeBinomial; mean = 1.5, dispersion = 0.5)
    ref = NegativeBinomial(0.5, 0.5 / (0.5 + 1.5))
    @test mean(d) ≈ 1.5
    @test var(d) ≈ var(ref)
    for y in 0:8
        @test logpdf(d, y) ≈ logpdf(ref, y)
    end
    rows = parameter_rows(d)
    @test [r.name for r in rows] == [:dispersion, :mean]
    @test [r.value for r in rows] == [0.5, 1.5]
    @test all(r -> r.support == (0.0, Inf), rows)
    @test all(r -> r.prior isa Distribution, rows)
    @test DistributionsInference.flat_dimension(d) == 2
end

@testitem "reconstruct_rows rebuilds the wrapper in its own parameters" begin
    using DistributionsInference, Distributions, ReparameterisedDistributions
    d = reparameterise(NegativeBinomial; mean = 1.5, dispersion = 0.5)
    rebuilt = DistributionsInference.reconstruct_rows(d, [3.0, 2.0])
    @test rebuilt isa typeof(d)
    @test params(rebuilt) == (3.0, 2.0)
    @test mean(rebuilt) ≈ 2.0
    @test_throws DimensionMismatch DistributionsInference.reconstruct_rows(
        d, [2.0]
    )
    # A boundary proposal scores as non-finite rather than throwing.
    edge = DistributionsInference.reconstruct_rows(d, [0.0, 1.0])
    @test !isfinite(logpdf(edge, 1))
    @test @inferred(DistributionsInference.reconstruct_rows(d, [3.0, 2.0])) isa
        typeof(d)
end

@testitem "A reparameterised gamma by mean and sd is fittable and bounded as it is" begin
    using DistributionsInference, Distributions, ReparameterisedDistributions
    g = reparameterise(Gamma; mean = 4.0, sd = 2.0)
    rows = parameter_rows(g)
    @test [r.name for r in rows] == [:mean, :sd]
    @test all(r -> r.support == (0.0, Inf), rows)
    rebuilt = DistributionsInference.reconstruct_rows(g, [6.0, 1.0])
    @test mean(rebuilt) ≈ 6.0
    @test std(rebuilt) ≈ 1.0
    b = reparameterise(Beta; mean = 0.4, sd = 0.1)
    @test parameter_rows(b)[1].support == (0.0, 1.0)
    @test parameter_rows(b)[1].prior == Uniform(0, 1)
end

@testitem "A reparameterised negative binomial fits counts and reads back in mean and dispersion" begin
    using DistributionsInference, Distributions, ReparameterisedDistributions
    using Bijectors, Optim, LogDensityProblems, Random
    truth = reparameterise(NegativeBinomial; mean = 1.8, dispersion = 0.6)
    counts = rand(Random.Xoshiro(7), truth, 2000)
    template = reparameterise(NegativeBinomial; mean = 1.0, dispersion = 1.0)
    prob = distribution_to_logdensity(template, counts; unconstrained = true)
    z0 = DistributionsInference.to_unconstrained(prob)
    f(z) = -LogDensityProblems.logdensity(prob, z)
    res = Optim.optimize(f, z0, NelderMead(), Optim.Options(iterations = 300))
    fitted = DistributionsInference.objective_to_distribution(
        prob, Optim.minimizer(res)
    )
    @test fitted isa typeof(template)
    @test params(fitted)[2] ≈ 1.8 rtol = 0.15
    @test params(fitted)[1] ≈ 0.6 rtol = 0.3
end

@testitem "A reparameterised negative binomial builds a Turing and a Wren model that match" begin
    using DistributionsInference, Distributions, ReparameterisedDistributions
    using DynamicPPL, Wren, ForwardDiff, LogDensityProblems
    counts = [0, 1, 3, 0, 2, 5, 1, 0, 0, 4]
    template = reparameterise(NegativeBinomial; mean = 1.5, dispersion = 0.8)
    prob = distribution_to_logdensity(template, counts)
    x = [0.9, 1.7]
    tm = distribution_to_turing(template, counts)
    cm = DynamicPPL.condition(
        tm, @varname(d.dispersion) => x[1], @varname(d.mean) => x[2]
    )
    @test DynamicPPL.logjoint(cm, DynamicPPL.VarInfo(cm)) ≈
        LogDensityProblems.logdensity(prob, x)
    @test distribution_to_wren(template, counts) !== nothing
end

# Fitting an object to data drawn from it gives back its parameters, for each
# kind of object the package fits.

@testitem "a fit recovers the parameters its data were drawn with" setup = [
    Fits, OptimFit,
] begin
    using CensoredDistributions: double_interval_censored
    using ComposedDistributions: sequential, uncertain
    using ConvolvedDistributions: convolved
    using DistributionsInference: with_priors
    using ForwardDiff, LinearAlgebra, Random
    using LoweredDistributions: PhaseType, PhaseTypeDist
    using ModifiedDistributions: affine, modify
    using Optim.ADTypes: AutoForwardDiff
    using ReparameterisedDistributions: reparameterise

    law = Gamma(2.0, 1.5)
    tree = sequential(:a => Gamma(2.0, 1.0), :b => LogNormal(0.5, 0.4))
    phases = PhaseType([1.0, 0.0], [-2.0 2.0; 0.0 -0.5])
    censored = double_interval_censored(
        LogNormal(1.5, 0.5), Uniform(0, 1); interval = 1.0
    )
    convolution = convolved(Gamma(2.0, 1.0), Normal(1.0, 0.5))
    counts = reparameterise(NegativeBinomial; mean = 1.5, dispersion = 0.5)
    # The object to fit, and what its data are drawn from where that differs.
    for (kind, template, truth...) in (
            ("law", law),
            ("one parameter held", with_priors(law; theta = nothing), law),
            ("truncated", truncated(LogNormal(0.5, 0.4); upper = 3.0)),
            ("censored", censored),
            ("affine", affine(law; scale = 1.5, shift = 0.5)),
            ("modified", modify(law, 0.5)),
            ("convolved", convolution),
            ("reparameterised", counts),
            ("lowered", PhaseTypeDist(phases, 1.0)),
            ("tree", uncertain(tree), tree),
        )
        @testset "$kind" begin
            rng = Xoshiro(45)
            source = isempty(truth) ? template : only(truth)
            records = [rand(rng, source) for _ in 1:1000]
            prob = to_logdensity(template, records; unconstrained = true)
            score(z) = -LogDensityProblems.logdensity(prob, z)
            expected = to_unconstrained(prob)
            # The template holds the true values, so start away from them.
            result = Optim.optimize(
                score, expected .+ 0.3, LBFGS(); autodiff = AutoForwardDiff()
            )
            @test Optim.converged(result)
            estimate = Optim.minimizer(result)
            curvature = ForwardDiff.hessian(score, estimate)
            errors = sqrt.(diag(inv(curvature)))
            # A flat density has large errors and would accept any estimate.
            @test all(<(1), errors)
            @test all(abs.(estimate .- expected) .< 4 .* errors)
        end
    end
end

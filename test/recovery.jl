# Fitting an object to data drawn from it gives back its parameters, for each
# kind of object the package fits.

@testitem "a fit recovers the parameters its data were drawn with" setup = [
    Fits, OptimFit,
] begin
    using CensoredDistributions: double_interval_censored
    using ComposedDistributions: sequential
    using ConvolvedDistributions: convolved
    using InferenceAdapters: uncertain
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
    scaled(d) = affine(d; scale = 1.5, shift = 0.5)
    # The object to fit, and what its data are drawn from where that differs.
    for (kind, given, truth...) in (
            ("law", law),
            ("one parameter held", uncertain(law, :alpha => LogNormal()), law),
            ("truncated", truncated(LogNormal(0.5, 0.4); upper = 3.0)),
            ("censored", censored),
            # A free scale cannot be told from `theta`, so it stays known.
            ("affine", scaled(uncertain(law)), scaled(law)),
            ("modified", modify(law, 0.5)),
            ("convolved", convolution),
            ("reparameterised", counts),
            ("lowered", PhaseTypeDist(phases, 1.0)),
            ("tree", tree),
        )
        @testset "$kind" begin
            rng = Xoshiro(45)
            source = isempty(truth) ? given : only(truth)
            template = isempty(truth) ? uncertain(given) : given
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

# Each delay is in whole days and seen only if it ends within its follow-up.
# The parameters of the two stages are not known apart, but their sum is.
@testitem "delays seen for a limited time recover a convolution" setup = [
    Fits, OptimFit,
] begin
    using CensoredDistributions: double_interval_censored
    using ConvolvedDistributions: convolved
    using ForwardDiff, Random
    using Optim.ADTypes: AutoForwardDiff

    truth = convolved(Gamma(2.0, 1.0), Exponential(2.0))
    rng = Xoshiro(4)
    drawn = [
        (; delay = floor(rand(rng) + rand(rng, truth)), upper = rand(rng, 5:15))
            for _ in 1:700
    ]
    records = filter(r -> r.delay < r.upper, drawn)
    delays = [r.delay for r in records]
    uppers = [r.upper for r in records]
    function loglik(law, delays)
        observed = double_interval_censored(
            law, Uniform(0, 1); upper = uppers, interval = 1
        )
        return logpdf(observed, delays)
    end
    template = InferenceAdapters.uncertain(
        convolved(Gamma(1.5, 1.5), Exponential(1.0))
    )
    prob = to_logdensity(template, delays; loglik, unconstrained = true)
    result = Optim.optimize(
        z -> -LogDensityProblems.logdensity(prob, z), to_unconstrained(prob),
        LBFGS(); autodiff = AutoForwardDiff()
    )
    fit = from_inference(prob, Optim.minimizer(result))
    @test mean(fit) ≈ mean(truth) rtol = 0.1
    @test median(fit) ≈ median(truth) rtol = 0.1
end

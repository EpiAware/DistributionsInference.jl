@testitem "the likelihood alone gives the maximum likelihood fit" setup = [
    Fits,
] begin
    using Bijectors, Optim, Random
    using Statistics: std

    y = rand(Xoshiro(1), Gamma(2.0, 1.5), 50)
    # For a `LogNormal`, `fit_mle` divides by one less than the number.
    lognormal = LogNormal(mean(log.(y)), std(log.(y); corrected = false))
    for (start, best) in (
            Gamma(1.0, 1.0) => fit_mle(Gamma, y),
            Exponential(1.0) => fit_mle(Exponential, y),
            LogNormal(0.0, 1.0) => lognormal,
        )
        expected = collect(params(best))
        fits = map((false, true)) do unconstrained
            prob = to_logdensity(start, y; unconstrained, priors = false)
            z = unconstrained ? to_unconstrained(prob) : collect(params(start))
            result = Optim.optimize(
                z -> -logdensity(prob, z), z, NelderMead(),
                Optim.Options(; g_tol = 1.0e-12, iterations = 5000)
            )
            @test -Optim.minimum(result) ≈ loglikelihood(best, y)
            collect(params(from_inference(prob, Optim.minimizer(result))))
        end
        @test fits[1] ≈ expected rtol = 1.0e-5
        @test fits[2] ≈ expected rtol = 1.0e-5
    end
end

@testitem "without priors a parameter covers its support" setup = [
    Fits,
] begin
    using Bijectors

    # The prior of the shape ends at 1, and that is not part of the likelihood.
    capped = with_priors(Gamma(0.5, 1.0); alpha = Uniform(0.0, 1.0))
    x = [2.5, 0.8]
    @test logdensity(to_logdensity(capped, data), x) == -Inf
    prob = to_logdensity(capped, data; priors = false)
    @test @inferred(logdensity(prob, x)) ≈ loglik(x...)
    @test logdensity(prob, [-1.0, 0.8]) == -Inf
    free = to_logdensity(capped, data; priors = false, unconstrained = true)
    @test @inferred(logdensity(free, to_unconstrained(free, x))) ≈ loglik(x...)

    # A parameter that is held stays so.
    held = with_priors(Gamma(2.0, 0.8); theta = nothing)
    prob = to_logdensity(held, data; priors = false)
    @test logdensity(prob, [2.5]) ≈ loglik(2.5, 0.8)
    @test from_inference(prob, [2.5]) == Gamma(2.5, 0.8)

    # The likelihood can be one of the caller's own, over arrays.
    line = (-Inf, Inf)
    rows = [
        row(:a, zeros(2), Normal(), line),
        row(:b, zeros(2), MvNormal([1.0 0.5; 0.5 1.0]), line),
        row(:c, ones(2), product_distribution([Gamma(2.0, 1.0), Gamma()])),
    ]
    total(rows, data) = sum(r -> sum(abs2, r.value), rows)
    prob = to_logdensity(rows, nothing; loglik = total, priors = false)
    @test logdensity(prob, 1.0:6.0) ≈ sum(abs2, 1:6)

    unknown = [row(:a, 1.0, Normal(), nothing)]
    @test_throws "range of parameter `a` is not known" to_logdensity(
        unknown, data; loglik = no_data, priors = false
    )
end

@testitem "a prior the model needs cannot be left out" setup = [
    Fits, Trees,
] begin
    using ConvolvedDistributions: convolved
    using DistributionsInference: model_priors
    using ModifiedDistributions: affine

    centred = compose(
        (
            x = uncertain(
                Gamma(2.0, 1.0); alpha = pool(
                    :g, LogNormal(); noncentred = false
                )
            ),
        )
    )
    members = Symbol.(["north", "east", "south"], ".alpha.z")
    pooled = first(noncentred_tree.components)
    refused = (
        noncentred_tree => members, centred => [Symbol("x.alpha")],
        with_priors(noncentred_tree, members[1] => Normal(0.0, 2.0)) => members,
        pooled => [Symbol("alpha.z")],
        affine(pooled; scale = 2.0) => [Symbol("alpha.z")],
        convolved(pooled, Gamma(2.0, 1.0)) => [Symbol("c1.alpha.z")],
        # `extra_logprior` may be part of the model.
        NoPriorLeaf(2.0, 1.0) => [:shape],
    )
    for (obj, names) in refused
        @test model_priors(obj) == names
        @test_throws ["part of the model", string(names[end])] to_logdensity(
            obj, data; loglik = no_data, priors = false
        )
    end
    for obj in (
            Gamma(2.0, 1.0), leaf, plain_tree, chain_tree,
            convolved(Gamma(2.0, 1.0), Gamma(1.0, 1.0)),
        )
        @test isempty(model_priors(obj))
    end

    shares = [row(:p, [0.4, 0.6], Dirichlet([1.0, 1.0]), (0.0, 1.0))]
    @test_throws ["`p`", "Dirichlet"] to_logdensity(
        shares, data; loglik = no_data, priors = false
    )
    @test_throws ["`true` or `false`", "with_priors"] to_logdensity(
        Gamma(2.0, 1.0), data; priors = (alpha = LogNormal(),)
    )
end

@testitem "an optimum of the likelihood has no trace of the scale" setup = [
    Fits,
] begin
    using Bijectors, ForwardDiff

    # Eight delays, where a posterior mode is far from `fit_mle`.
    y = [1.2, 5.9, 3.1, 2.4, 4.4, 0.7, 6.3, 3.6]
    best = fit_mle(Gamma, y)
    slope(prob, x) = ForwardDiff.gradient(x -> logdensity(prob, x), x)
    x = collect(params(best))
    prob = to_logdensity(Gamma(1.0, 1.0), y; priors = false)
    @test slope(prob, x) ≈ zeros(2) atol = 1.0e-6
    free = to_logdensity(
        Gamma(1.0, 1.0), y; priors = false, unconstrained = true
    )
    @test slope(free, to_unconstrained(free, x)) ≈ zeros(2) atol = 1.0e-6
    # With priors, the log-Jacobian moves the optimum.
    default = to_logdensity(Gamma(1.0, 1.0), y; unconstrained = true)
    @test !isapprox(
        slope(default, to_unconstrained(default, x)), zeros(2); atol = 0.1
    )
end

# `from_inference` and `to_parameters` on a chain or on raw draws: every draw,
# a mixture of them, or a summary of them.

@testitem "each readback of a chain" setup = [Fits] begin
    draws = [1.0, 2.0, 3.0, 4.0]
    chain = chain_of(:shape => draws)

    each = from_inference(gamma_leaf, chain; each = true)
    @test each == Gamma.(draws, 1.0)
    @test to_parameters(gamma_leaf, chain) == (; shape = draws)

    mixture = from_inference(gamma_leaf, chain)
    @test mixture isa MixtureModel
    @test components(mixture) == each
    @test probs(mixture) ≈ fill(0.25, 4)

    # A summary is taken before the law is built, so this is not the mixture.
    for summary in (mean, median)
        fitted = from_inference(gamma_leaf, chain, summary)
        @test fitted == Gamma(summary(draws), 1.0)
        @test pdf(fitted, 1.0) != pdf(mixture, 1.0)
    end
end

@testitem "only a mixture needs the object to be a Distribution" setup = [
    Fits,
] begin
    draws = [1.0, 2.0, 3.0, 4.0]
    chain = chain_of(:shape => draws)
    each = from_inference(leaf, chain; each = true)
    @test [d.shape for d in each] == draws
    @test from_inference(leaf, chain, median) == Leaf(2.5, 1.0, shape_prior)
    @test_throws ["ArgumentError", "Leaf", "Distribution"] from_inference(
        leaf, chain
    )
end

@testitem "the draws keyword selects from the chains end to end" setup = [
    Fits,
] begin
    using Random

    # Two chains, with values that show which one a draw is from.
    draws = [1.0 10.0; 2.0 20.0; 3.0 30.0]
    pooled = vec(draws)
    chain = chain_of(:shape => draws)
    shapes(; kwargs...) =
        shape.(from_inference(gamma_leaf, chain; each = true, kwargs...))

    for (selection, expected) in (
            nothing => pooled, 1:3 => draws[:, 1], 4:6 => draws[:, 2],
            [1, 3, 5] => pooled[[1, 3, 5]],
        )
        @test shapes(; draws = selection) == expected
        @test to_parameters(gamma_leaf, chain; draws = selection).shape ==
            expected
        mixture = from_inference(gamma_leaf, chain; draws = selection)
        @test shape.(components(mixture)) == expected
        fitted = from_inference(gamma_leaf, chain, mean; draws = selection)
        @test fitted.α ≈ mean(expected)
    end

    # A number is a random subset of all the chains, set by `rng`.
    subset = shapes(; draws = 4, rng = Xoshiro(7))
    @test subset == shapes(; draws = 4, rng = Xoshiro(7))
    @test to_parameters(
        gamma_leaf, chain; draws = 4, rng = Xoshiro(7)
    ).shape == subset
    @test allunique(subset)
    @test subset ⊆ pooled
    @test !(subset ⊆ draws[:, 1]) && !(subset ⊆ draws[:, 2])
end

@testitem "a selection of draws that cannot be made is refused" setup = [
    Fits,
] begin
    using Bijectors

    chain = chain_of(:shape => [10.0, 20.0, 30.0, 40.0])
    readbacks = (
        draws -> from_inference(gamma_leaf, chain; draws, each = true),
        draws -> to_parameters(gamma_leaf, chain; draws),
        draws -> from_inference(gamma_leaf, chain; draws),
        draws -> from_inference(gamma_leaf, chain, mean; draws),
    )
    # Out of range, naming the four draws there are, or of the wrong type.
    for readback in readbacks
        for draws in (1:10, [1, 99], [-1, 2], [0, 2], 5)
            @test_throws ["ArgumentError", "4"] readback(draws)
        end
        @test_throws ArgumentError readback("nope")
    end
    # No draws give an empty vector, but not a mixture or a summary.
    for draws in (0, Int[])
        @test readbacks[1](draws) == Gamma[]
        for readback in readbacks[3:4]
            @test_throws ["ArgumentError", "empty"] readback(draws)
        end
        @test_throws ["ArgumentError", "selected draw"] begin
            to_parameter_distribution(gamma_leaf, chain; draws)
        end
    end
end

@testitem "a chain that does not fit the object is refused" setup = [
    Fits,
] begin
    other = chain_of(:not_shape => [2.0])
    @test_throws ArgumentError from_inference(gamma_leaf, other; each = true)
    @test_throws ArgumentError from_inference(gamma_leaf, other)
    @test_throws ArgumentError from_inference(gamma_leaf, other, mean)
    @test_throws ["ArgumentError", "no method for a chain of type"] begin
        from_inference(leaf, nothing)
    end
    @test_throws ["ArgumentError", "to_parameters", "String"] begin
        to_parameters(leaf, "not a chain")
    end
end

@testitem "raw draws are read back without a chain" setup = [Fits] begin
    using Bijectors

    draws = [1.0, 2.0, 3.0, 10.0, 20.0, 30.0]
    for raw in (collect(draws'), [[v] for v in draws])
        each = from_inference(gamma_leaf, raw; nchains = 2, each = true)
        @test shape.(each) == draws
        @test components(from_inference(gamma_leaf, raw; nchains = 2)) == each
        fitted = from_inference(gamma_leaf, raw, sum; nchains = 2)
        @test fitted.α ≈ sum(draws)
        second = (; nchains = 2, draws = 4:6)
        @test shape.(from_inference(gamma_leaf, raw; second..., each = true)) ==
            draws[4:6]
        @test to_parameters(gamma_leaf, raw; second...).shape == draws[4:6]
        law = to_parameter_distribution(gamma_leaf, raw; nchains = 2)
        @test mean(law.normal) ≈ [mean(log.(draws))]
        # The draws must divide between the chains.
        @test_throws ["ArgumentError", "6", "4"] from_inference(
            gamma_leaf, raw; nchains = 4, each = true
        )
    end
end

@testitem "to_parameter_distribution is normal on the unconstrained scale" setup =
    [Fits] begin
    using Bijectors
    using Statistics: cov

    # Correlated, but not exactly, on the log scale.
    log_shape = [-1.0, -0.5, 0.0, 0.5, 1.0, 1.5]
    offsets = [0.1, -0.05, 0.08, -0.12, 0.03, -0.07]
    two_chain(log_shape, log_scale) = chain_of(
        Symbol("leaf.shape") => reshape(exp.(log_shape), :, 2),
        Symbol("leaf.scale") => reshape(exp.(log_scale), :, 2)
    )
    log_scale = 2 .* log_shape .+ offsets
    chain = two_chain(log_shape, log_scale)
    law = to_parameter_distribution(two_leaf, chain)
    gaussian = law.normal
    @test gaussian isa MvNormal
    @test mean(gaussian) ≈ [mean(log_shape), mean(log_scale)]
    @test cov(gaussian) ≈ cov([log_shape log_scale])
    @test abs(cov(gaussian)[1, 2]) > 1.0
    first_chain = to_parameter_distribution(two_leaf, chain; draws = 1:3)
    @test mean(first_chain.normal) ≈
        [mean(log_shape[1:3]), mean(log_scale[1:3])]

    # No Gaussian fits one parameter that is a multiple of the other, or as
    # many draws as parameters.
    @test_throws ["ArgumentError", "not positive definite", "collinear"] begin
        collinear = two_chain(log_shape, 2 .* log_shape)
        to_parameter_distribution(two_leaf, collinear)
    end
    @test_throws ["ArgumentError", "2 draw", "2 parameter"] begin
        to_parameter_distribution(two_leaf, chain; draws = 1:2)
    end
end

@testitem "an object reports its parameters in a form of its own" setup = [
    Fits,
] begin
    using InferenceAdapters: uncertain
    using Bijectors

    # Fitted by a turned pair, and reported by the pair itself.
    struct Turned end
    InferenceAdapters.parameter_rows(::Turned) = [
        row(:sum, [3.0, -1.0], Normal(), (-Inf, Inf)),
        row(:spread, 0.5, Exponential(), (0.0, Inf)),
    ]
    InferenceAdapters.reconstruct_rows(::Turned, x::AbstractVector) =
        (; pair = [x[1] + x[2], x[1] - x[2]], spread = x[3])
    InferenceAdapters.reported_parameters(::Turned, draws) = (;
        pair = [[s[1] + s[2], s[1] - s[2]] for s in draws.sum], draws.spread,
    )

    draws = [1.0 2.0 0.5 0.1; 0.5 1.0 0.2 0.3; 0.4 0.6 0.5 0.9]
    chain = to_chain(Turned(), draws)
    prob = to_logdensity(Turned(), data; loglik = no_data)
    for (obj, given) in (
            (Turned(), draws), (Turned(), chain), (prob, draws), (prob, chain),
            (uncertain(Turned(), :spread => Exponential(2.0)), draws),
        )
        reported = to_parameters(obj, given)
        @test keys(reported) == (:pair, :spread)
        @test reported.pair[2] == [3.0, 1.0]
        @test reported.spread == draws[3, :]
        @test from_inference(obj, given; each = true)[2].pair == [3.0, 1.0]
        law = to_parameter_distribution(obj, given; draws = 1:4)
        @test InferenceAdapters.parameter_names(law) == [:sum, :spread]
        @test law.normal.μ[1:2] ≈ vec(mean(draws[1:2, :]; dims = 2))
    end

    # A parameter held at its value is there to be used, and is not reported.
    held = uncertain(Turned(), (:sum, 1) => 3.0, (:sum, 2) => -1.0)
    @test to_parameters(held, draws[3:3, :]) ==
        (; pair = fill([2.0, 4.0], 4), spread = draws[3, :])
    held = uncertain(Turned(); spread = 0.5)
    @test keys(to_parameters(held, draws[1:2, :])) == (:pair,)
end

# `to_turing` builds a DynamicPPL model with a site for each estimated row.

@testitem "a Turing model scores what logdensity does" setup = [Fits] begin
    using DynamicPPL, ForwardDiff

    # An `extra_logprior` that depends on the estimated value.
    struct PooledPair{S <: Real}
        a::Float64
        b::Float64
        mu::S
    end
    Distributions.logpdf(p::PooledPair, y::Real) = logpdf(Normal(p.mu, 1.0), y)
    DistributionsInference.parameter_rows(p::PooledPair) = [
        row(:mu, p.mu, Normal(0.0, 1.0), (-Inf, Inf)),
        row(:a, p.a, nothing, (-Inf, Inf)), row(:b, p.b, nothing, (-Inf, Inf)),
    ]
    DistributionsInference.reconstruct_rows(p::PooledPair, x::AbstractVector) =
        PooledPair(p.a, p.b, x[1])
    DistributionsInference.extra_logprior(::PooledPair, p, x, ::Any) =
        sum(logpdf.(Normal(p.mu, 1.0), [p.a, p.b]))

    for (obj, values) in (
            leaf => (@varname(d.shape) => 2.3,),
            NoPriorLeaf(2.0, 1.0) => (@varname(d.shape) => 2.3,),
            PooledPair(0.2, -0.1, 0.0) => (@varname(d.mu) => 0.7,),
            two_leaf => (
                @varname(d.leaf.shape) => 2.3, @varname(d.leaf.scale) => 1.1,
            ),
        )
        model = to_turing(obj, data)
        @test Set(keys(DynamicPPL.VarInfo(model))) == Set(first.(values))
        prob = to_logdensity(obj, data)
        x = collect(last.(values))
        given = DynamicPPL.condition(model, values...)
        @test DynamicPPL.logjoint(given, DynamicPPL.VarInfo(given)) ≈
            logdensity(prob, x)
        # A sampler reaches the model through `LogDensityProblems`. The AD
        # tests check each route alone, so this ties their gradients together.
        ldf = DynamicPPL.LogDensityFunction(model)
        score(x) = LogDensityProblems.logdensity(ldf, x)
        @test @inferred(score(x)) ≈ logdensity(prob, x)
        @test ForwardDiff.gradient(score, x) ≈
            ForwardDiff.gradient(x -> logdensity(prob, x), x)
    end
end

@testitem "a larger model can use the law of a Turing model" setup = [
    Fits,
] begin
    using DynamicPPL

    @model function shifted(inner)
        law ~ to_submodel(inner, false)
        law === nothing && return nothing
        DynamicPPL.@addlogprob! -abs2(mean(law) - 3)
        return law
    end
    fit = to_turing(Gamma(2.0, 1.0), data)
    ldf = DynamicPPL.LogDensityFunction(shifted(fit))
    score(x) = LogDensityProblems.logdensity(ldf, x)
    fitted = logdensity(to_logdensity(Gamma(2.0, 1.0), data), [2.3, 1.1])
    @test score([2.3, 1.1]) ≈ fitted - abs2(2.3 * 1.1 - 3)
    @test score([-2.3, 1.1]) == -Inf
end

@testitem "a parameter of a Turing model can be fixed" setup = [Fits] begin
    using DynamicPPL, ForwardDiff

    # Its prior is dropped, and the vector then mixes a plain number with the
    # number type of the gradient.
    model = DynamicPPL.fix(
        to_turing(two_leaf, data), @varname(d.leaf.scale) => 1.25
    )
    ldf = DynamicPPL.LogDensityFunction(model)
    score(x) = LogDensityProblems.logdensity(ldf, x)
    expected(x) = logpdf(shape_prior, x[1]) + loglik(x[1], 1.25)
    @test score([2.4]) ≈ expected([2.4])
    @test ForwardDiff.gradient(score, [2.4]) ≈
        ForwardDiff.gradient(expected, [2.4])
end

@testitem "to_turing takes a prefix and a likelihood" setup = [Fits] begin
    using DynamicPPL

    model = to_turing(leaf, data; prefix = :custom, loglik = no_data)
    @test string.(keys(DynamicPPL.VarInfo(model))) == ["custom.shape"]
    given = DynamicPPL.condition(model, @varname(custom.shape) => 2.3)
    @test DynamicPPL.logjoint(given, DynamicPPL.VarInfo(given)) ≈
        logpdf(shape_prior, 2.3)
end

@testitem "a chain keyed by VarName reads back" setup = [Fits] begin
    using DynamicPPL: VarName, @varname
    using DynamicPPL: DynamicPPL

    shapes, scales = [2.1, 1.8, 2.6, 2.2], [1.0, 1.3, 0.8, 1.1]
    chain = chain_of(@varname(d.shape) => shapes; key = VarName)
    each = from_inference(gamma_leaf, chain; each = true)
    @test params.(each) == tuple.(shapes, 1.0)
    @test from_inference(gamma_leaf, chain, mean).α ≈ mean(shapes)
    mixture = from_inference(gamma_leaf, chain)
    @test mixture isa MixtureModel
    @test mean(mixture) ≈ mean(shapes)

    dotted = chain_of(
        @varname(d.leaf.shape) => shapes, @varname(d.leaf.scale) => scales;
        key = VarName
    )
    @test from_inference(two_leaf, dotted; each = true) ==
        TwoParamLeaf.(shapes, scales)
    fitted = from_inference(two_leaf, dotted, mean)
    @test [fitted.shape, fitted.scale] ≈ [mean(shapes), mean(scales)]

    # The wrong prefix, or no draws at all, matches nothing.
    @test_throws ArgumentError from_inference(
        gamma_leaf, chain; prefix = :wrong
    )
    @test_throws ArgumentError from_inference(
        gamma_leaf, empty_chain(5; key = VarName), mean
    )
end

@testitem "a chain sampled by Turing reads back" setup = [Fits] begin
    using DynamicPPL, Random, Turing
    using FlexiChains: FlexiChain, niters

    chain = sample(
        Xoshiro(1), to_turing(leaf, data), NUTS(), 50;
        chain_type = FlexiChain{VarName}, progress = false
    )
    @test chain isa FlexiChain{VarName}
    @test niters(chain) == 50
    fitted = from_inference(leaf, chain, mean)
    @test fitted.scale == leaf.scale
    @test fitted.shape ≈ mean(to_parameters(leaf, chain).shape)
    @test length(from_inference(leaf, chain; each = true)) == 50
end

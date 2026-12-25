# `to_wren` builds a Wren model with one site, a named tuple of the estimated
# rows.

@testitem "a Wren model scores what logdensity does" setup = [Fits] begin
    using Wren

    weighted(obj, records) = sum(w * logpdf(obj, y) for (y, w) in records)
    records = [(1.5, 2.0), (2.0, 5.0), (3.2, 1.0)]
    for (obj, data, x, kwargs) in (
            (leaf, data, [2.5], (;)),
            (NoPriorLeaf(2.0, 1.0), data, [2.5], (;)),
            (two_leaf, data, [2.1, 1.3], (;)),
            (leaf, records, [2.4], (; loglik = weighted)),
        )
        model = to_wren(obj, data; kwargs...)
        @test model isa Wren.WrenCore.Model
        θ = NamedTuple{Tuple(names_of(estimated_rows(obj)))}(x)
        @test Wren.logjoint(model, Wren.VarNamedTuple(Dict(Wren.@vn(θ) => θ))) ≈
            logdensity(to_logdensity(obj, data; kwargs...), x)
    end
end

@testitem "a chain sampled by Wren goes through every readback" setup = [
    Fits,
] begin
    using Bijectors, ForwardDiff, Random, Wren
    using FlexiChains: Extra, FlexiChain, nchains, niters

    # Integers in a prior are promoted, and the truth is found.
    truth = Gamma(3.0, 1.5)
    template = GammaLeaf(2.0, 1.5, LogNormal(0, 1))
    model = to_wren(template, rand(Xoshiro(1), truth, 500))
    chain = Wren.nuts(
        Xoshiro(2), model, 200, 2;
        adtype = Wren.AutoForwardDiff(), progress = false
    )
    @test chain isa FlexiChain{<:Wren.VarName}
    @test (niters(chain), nchains(chain)) == (200, 2)
    @test Extra(:acceptance_rate) in keys(chain)
    @test Extra(:logjoint) in keys(chain)

    fitted = from_inference(template, chain, mean)
    @test fitted.α ≈ 3.0 atol = 0.5
    @test fitted.θ == 1.5
    each = from_inference(template, chain; each = true)
    @test length(each) == 400
    @test mean(shape, each) ≈ fitted.α
    mixture = from_inference(template, chain)
    @test ncomponents(mixture) == 400
    @test mean(mixture) ≈ mean(mean, each)
    @test to_parameters(template, chain) == (; shape = shape.(each))
    gaussian = to_parameter_distribution(template, chain)
    @test gaussian isa MvNormal
    @test length(gaussian) == 1

    # Two parameters with dotted names.
    chain = Wren.nuts(
        Xoshiro(7), to_wren(two_leaf, data), 20, 1;
        adtype = Wren.AutoForwardDiff(), progress = false
    )
    draws = to_parameters(two_leaf, chain)
    @test keys(draws) == (Symbol("leaf.shape"), Symbol("leaf.scale"))
    @test from_inference(two_leaf, chain; each = true) ==
        TwoParamLeaf.(draws...)

    # A chain of some other model is refused.
    foreign = chain_of(Wren.@vn(other) => collect(1.0:5.0); key = Wren.VarName)
    @test_throws ArgumentError from_inference(leaf, foreign; each = true)
end

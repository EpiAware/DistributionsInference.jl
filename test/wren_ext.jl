@testitem "distribution_to_wren: builds a Wren model whose logjoint matches logdensity" setup = [
    TuringFixture,
] begin
    using DistributionsInference, Distributions, Wren
    using Wren: WrenCore

    leaf = TuringGammaLeaf(2.0, 1.5, LogNormal(log(2.0), 0.2))
    data = [1.5, 2.0, 3.2, 2.8, 1.9]

    model = distribution_to_wren(leaf, data)
    @test model isa WrenCore.Model

    prob = distribution_to_logdensity(leaf, data)
    for x in (1.2, 2.5, 3.8)
        @test WrenCore.logjoint(model, (θ = (shape = x,),)) ≈ logdensity(prob, [x])
    end

    two = TwoParamLeaf(2.0, 1.0)
    two_model = distribution_to_wren(two, data)
    two_prob = distribution_to_logdensity(two, data)
    expected_joint = logdensity(two_prob, [2.1, 1.3])
    got_joint = WrenCore.logjoint(
        two_model,
        (θ = NamedTuple{(Symbol("leaf.shape"), Symbol("leaf.scale"))}((2.1, 1.3)),),
    )
    @test got_joint ≈ expected_joint
end

@testitem "distribution_to_wren: custom loglik matches logdensity" setup = [TuringFixture] begin
    using DistributionsInference, Distributions, Wren
    using Wren: WrenCore

    leaf = TuringGammaLeaf(2.0, 1.5, LogNormal(log(2.0), 0.2))
    data = [(1.5, 2.0), (2.0, 5.0), (3.2, 1.0)]
    weighted_ll(obj, recs) = sum(w * logpdf(obj, y) for (y, w) in recs)

    model = distribution_to_wren(leaf, data; loglik = weighted_ll)
    prob = distribution_to_logdensity(leaf, data; loglik = weighted_ll)
    @test WrenCore.logjoint(model, (θ = (shape = 2.4,),)) ≈ logdensity(prob, [2.4])
end

@testitem "distribution_to_wren(obj, data, nsamples): samples and reads back with Extra diagnostics" setup = [
    TuringFixture,
] begin
    using DistributionsInference, Distributions, Wren, ForwardDiff, Bijectors, Random
    using FlexiChains: FlexiChains, FlexiChain, Extra

    scale = 1.5
    leaf = TuringGammaLeaf(2.0, scale, LogNormal(log(2.0), 0.2))
    data = [1.5, 2.0, 3.2, 2.8, 1.9]

    Random.seed!(1)
    chain = distribution_to_wren(leaf, data, 150)

    @test chain isa FlexiChain{<:Wren.VarNames.VarName}
    @test FlexiChains.niters(chain) == 150
    @test FlexiChains.nchains(chain) == 1
    @test Extra(:acceptance_rate) in keys(chain)
    @test Extra(:logjoint) in keys(chain)

    fitted = inference_to_distribution(leaf, chain, mean)
    @test fitted isa TuringGammaLeaf
    @test fitted.scale == scale
    @test fitted.shape > 0

    all_fitted = inference_to_distributions(leaf, chain)
    @test length(all_fitted) == 150
    @test mean(f -> f.shape, all_fitted) ≈ fitted.shape

    mm = inference_to_distribution(leaf, chain)
    @test mm isa MixtureModel
    @test Distributions.ncomponents(mm) == 150

    params_chain = inference_to_parameters(leaf, chain)
    @test params_chain isa FlexiChain{Symbol}
    @test Extra(:acceptance_rate) in keys(params_chain)
    @test vec(params_chain[:shape]) == [d.shape for d in all_fitted]

    param_dist = inference_to_parameter_distribution(leaf, chain)
    @test param_dist isa MvNormal
    @test length(param_dist) == 1
end

@testitem "distribution_to_wren acceptance: NUTS recovers the true parameter and handles Int priors" setup = [
    TuringFixture,
] begin
    using DistributionsInference, Distributions, Wren, ForwardDiff, Random

    rng = Random.Xoshiro(1)
    true_shape = 3.0
    scale = 1.5
    data = rand(rng, Gamma(true_shape, scale), 500)

    # Int prior hyperparameters must promote cleanly inside the Wren model.
    leaf = TuringGammaLeaf(2.0, scale, LogNormal(0, 1))

    Random.seed!(2)
    chain = distribution_to_wren(leaf, data, 400; nchains = 2)
    fitted = inference_to_distribution(leaf, chain, mean)

    @test abs(fitted.shape - true_shape) < 0.5
    @test fitted.scale == scale
end

@testitem "manual Wren.nuts VNChain works with all inference_to_* readbacks" setup = [
    TuringFixture,
] begin
    using DistributionsInference, Distributions, Wren, ForwardDiff, Random
    using FlexiChains: FlexiChains

    leaf = TwoParamLeaf(2.0, 1.0)
    data = [1.5, 2.0, 3.2, 2.8, 1.9]
    model = distribution_to_wren(leaf, data)

    chain = Wren.nuts(
        Random.Xoshiro(7), model, 120, 2;
        adtype = Wren.ADTypes.AutoForwardDiff(), progress = false
    )

    @test FlexiChains.nchains(chain) == 2
    @test FlexiChains.niters(chain) == 120
    dists = inference_to_distributions(leaf, chain)
    @test length(dists) == 240
    @test inference_to_distribution(leaf, chain, mean) isa TwoParamLeaf
    pchain = inference_to_parameters(leaf, chain)
    @test collect(FlexiChains.parameters(pchain)) == [Symbol("leaf.shape"), Symbol("leaf.scale")]
end

@testitem "distribution_to_wren guards: empty rows, missing prior, concrete fields, foreign chain, unavailable AD" setup = [
    ToyFixture, TuringFixture,
] begin
    using DistributionsInference, Distributions, Wren, ForwardDiff, Random
    using FlexiChains: FlexiChains

    data = [1.5, 2.0, 3.2]

    fixed_leaf = ToyGammaLeaf(2.0, 1.0)
    err_empty = try
        distribution_to_wren(fixed_leaf, data)
        nothing
    catch err
        err
    end
    @test err_empty isa ArgumentError
    @test occursin("distribution_to_logdensity", err_empty.msg)

    no_prior_leaf = NoPriorLeaf(2.0, 1.0)
    no_prior_err = try
        distribution_to_wren(no_prior_leaf, data)
        nothing
    catch err
        err
    end
    @test no_prior_err isa ArgumentError
    @test occursin("distribution_to_logdensity", no_prior_err.msg)

    struct WrenConcreteLeaf
        shape::Float64
        scale::Float64
        shape_prior::Distribution
    end
    Distributions.logpdf(d::WrenConcreteLeaf, y::Real) = logpdf(Gamma(d.shape, d.scale), y)
    function DistributionsInference.parameter_rows(d::WrenConcreteLeaf)
        return [
            (name = :shape, value = d.shape, prior = d.shape_prior, support = (0.0, Inf)),
            (name = :scale, value = d.scale, prior = nothing, support = (0.0, Inf)),
        ]
    end
    function DistributionsInference.reconstruct(d::WrenConcreteLeaf, x::AbstractVector)
        return WrenConcreteLeaf(x[1], d.scale, d.shape_prior)
    end

    concrete_leaf = WrenConcreteLeaf(2.0, 1.0, LogNormal(log(2.0), 0.2))
    @test_throws ArgumentError distribution_to_wren(concrete_leaf, data, 10)

    # Foreign FlexiChain{VarNames.VarName} lacking @vn(θ) throws ArgumentError.
    foreign = FlexiChains.FlexiChain{Wren.VarNames.VarName}(
        5, 1,
        Dict(
            FlexiChains.Parameter(Wren.VarNames.varname(:other)) => reshape(collect(1.0:5.0), 5, 1),
        )
    )
    leaf = TuringGammaLeaf(2.0, 1.5, LogNormal(log(2.0), 0.2))
    @test_throws ArgumentError inference_to_distributions(leaf, foreign)

    # Unavailable AD backend throws clear ArgumentError mentioning backend / ForwardDiff.
    @test_throws ArgumentError distribution_to_wren(
        leaf, data, 10; adtype = Wren.ADTypes.AutoEnzyme()
    )
end

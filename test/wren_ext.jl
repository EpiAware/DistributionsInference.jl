@testitem "to_wren: builds a Wren model whose logjoint matches logdensity" setup = [
    TuringFixture,
] begin
    using DistributionsInference, Distributions, Wren
    using DistributionsInference: to_logdensity, to_wren

    leaf = TuringGammaLeaf(2.0, 1.5, LogNormal(log(2.0), 0.2))
    data = [1.5, 2.0, 3.2, 2.8, 1.9]

    model = to_wren(leaf, data)
    @test model isa Wren.WrenCore.Model

    prob = to_logdensity(leaf, data)
    for x in (1.2, 2.5, 3.8)
        @test Wren.logjoint(
            model, Wren.VarNamedTuple(Dict(Wren.@vn(θ) => (shape = x,)))
        ) ≈ DistributionsInference.logdensity(prob, [x])
    end

    two = TwoParamLeaf(2.0, 1.0)
    two_model = to_wren(two, data)
    two_prob = to_logdensity(two, data)
    expected_joint = DistributionsInference.logdensity(two_prob, [2.1, 1.3])
    got_joint = Wren.logjoint(
        two_model,
        Wren.VarNamedTuple(
            Dict(
                Wren.@vn(θ) => NamedTuple{
                    (Symbol("leaf.shape"), Symbol("leaf.scale")),
                }((2.1, 1.3))
            )
        )
    )
    @test got_joint ≈ expected_joint
end

@testitem "to_wren: custom loglik and extra_logprior match logdensity" setup = [
    TuringFixture,
] begin
    using DistributionsInference, Distributions, Wren
    using DistributionsInference: to_logdensity, to_wren

    leaf = TuringGammaLeaf(2.0, 1.5, LogNormal(log(2.0), 0.2))
    data = [(1.5, 2.0), (2.0, 5.0), (3.2, 1.0)]
    weighted_ll(obj, recs) = sum(w * logpdf(obj, y) for (y, w) in recs)

    model = to_wren(leaf, data; loglik = weighted_ll)
    prob = to_logdensity(leaf, data; loglik = weighted_ll)
    @test Wren.logjoint(
        model, Wren.VarNamedTuple(Dict(Wren.@vn(θ) => (shape = 2.4,)))
    ) ≈ DistributionsInference.logdensity(prob, [2.4])

    struct ExtraPriorLeaf{S <: Real}
        shape::S
        scale::Float64
    end
    Distributions.logpdf(d::ExtraPriorLeaf, y::Real) = logpdf(
        Gamma(d.shape, d.scale), y
    )
    function DistributionsInference.parameter_rows(d::ExtraPriorLeaf)
        return [
            (
                name = :shape, value = d.shape,
                prior = LogNormal(log(2.0), 0.2), support = (0.0, Inf),
            ),
        ]
    end
    function DistributionsInference.reconstruct_rows(
            d::ExtraPriorLeaf, x::AbstractVector
        )
        return ExtraPriorLeaf(x[1], d.scale)
    end
    function DistributionsInference.extra_logprior(
            ::ExtraPriorLeaf, ::ExtraPriorLeaf, x::AbstractVector, ::Nothing
        )
        return -0.25 * (x[1] - 2.0)^2
    end

    extra_leaf = ExtraPriorLeaf(2.0, 1.5)
    obs = [1.5, 2.0, 3.2]
    extra_model = to_wren(extra_leaf, obs)
    extra_prob = to_logdensity(extra_leaf, obs)
    @test Wren.logjoint(
        extra_model, Wren.VarNamedTuple(Dict(Wren.@vn(θ) => (shape = 2.7,)))
    ) ≈ DistributionsInference.logdensity(extra_prob, [2.7])
end

@testitem "to_wren: a Wren.nuts chain reads back with Extra diagnostics" begin
    using DistributionsInference, Distributions, Wren, ForwardDiff, Bijectors
    using DistributionsInference: from_inference, to_parameter_distribution,
        to_parameters, to_wren
    using Random
    using FlexiChains: FlexiChains, FlexiChain, Extra

    struct WrenGammaDist{S <: Real}
        shape::S
        scale::Float64
        shape_prior::Distribution
    end
    Distributions.logpdf(d::WrenGammaDist, y::Real) = logpdf(
        Gamma(d.shape, d.scale), y
    )
    function DistributionsInference.parameter_rows(d::WrenGammaDist)
        return [
            (
                name = :shape, value = d.shape,
                prior = d.shape_prior, support = (0.0, Inf),
            ),
            (
                name = :scale, value = d.scale,
                prior = nothing, support = (0.0, Inf),
            ),
        ]
    end
    function DistributionsInference.reconstruct_rows(
            d::WrenGammaDist, x::AbstractVector
        )
        return Gamma(x[1], d.scale)
    end

    scale = 1.5
    leaf = WrenGammaDist(2.0, scale, LogNormal(log(2.0), 0.2))
    data = [1.5, 2.0, 3.2, 2.8, 1.9]

    Random.seed!(1)
    chain = Wren.nuts(
        Random.default_rng(), to_wren(leaf, data), 150, 1;
        adtype = Wren.AutoForwardDiff(), progress = false
    )

    @test chain isa FlexiChain{<:Wren.VarName}
    @test FlexiChains.niters(chain) == 150
    @test FlexiChains.nchains(chain) == 1
    @test Extra(:acceptance_rate) in keys(chain)
    @test Extra(:logjoint) in keys(chain)

    fitted = from_inference(leaf, chain, mean)
    @test fitted isa Gamma
    @test Distributions.scale(fitted) == scale
    @test fitted.α > 0

    all_fitted = from_inference(leaf, chain; each = true)
    @test length(all_fitted) == 150
    @test mean(Distributions.shape, all_fitted) ≈ fitted.α

    mm = from_inference(leaf, chain)
    @test mm isa MixtureModel
    @test Distributions.ncomponents(mm) == 150
    @test mean(mm) ≈ mean(mean.(all_fitted))

    # Aliases resolve through the same Wren VNChain methods.
    @test length(from_inference(leaf, chain; each = true)) == 150
    @test mean(from_inference(leaf, chain)) ≈ mean(mm)

    params = to_parameters(leaf, chain)
    @test params isa NamedTuple
    @test keys(params) == (:shape,)
    @test params.shape == Distributions.shape.(all_fitted)

    param_dist = to_parameter_distribution(leaf, chain)
    @test param_dist isa MvNormal
    @test length(param_dist) == 1
end

@testitem "to_wren acceptance: NUTS recovers the true parameter and handles Int priors" setup = [
    TuringFixture,
] begin
    using DistributionsInference, Distributions, Wren, ForwardDiff, Random
    using DistributionsInference: from_inference, to_wren

    rng = Random.Xoshiro(1)
    true_shape = 3.0
    scale = 1.5
    data = rand(rng, Gamma(true_shape, scale), 500)

    # Int prior hyperparameters must promote cleanly inside the Wren model.
    leaf = TuringGammaLeaf(2.0, scale, LogNormal(0, 1))

    Random.seed!(2)
    chain = Wren.nuts(
        Random.default_rng(), to_wren(leaf, data), 400, 2;
        adtype = Wren.AutoForwardDiff(), progress = false
    )
    fitted = from_inference(leaf, chain, mean)

    @test abs(fitted.shape - true_shape) < 0.5
    @test fitted.scale == scale
end

@testitem "manual Wren.nuts VNChain works with every readback" setup = [
    TuringFixture,
] begin
    using DistributionsInference, Distributions, Wren, ForwardDiff, Random
    using DistributionsInference: from_inference, to_parameters, to_wren
    using FlexiChains: FlexiChains

    leaf = TwoParamLeaf(2.0, 1.0)
    data = [1.5, 2.0, 3.2, 2.8, 1.9]
    model = to_wren(leaf, data)

    chain = Wren.nuts(
        Random.Xoshiro(7), model, 120, 2;
        adtype = Wren.AutoForwardDiff(), progress = false
    )

    @test FlexiChains.nchains(chain) == 2
    @test FlexiChains.niters(chain) == 120
    dists = from_inference(leaf, chain; each = true)
    @test length(dists) == 240
    @test from_inference(leaf, chain, mean) isa TwoParamLeaf
    params = to_parameters(leaf, chain)
    @test keys(params) == (Symbol("leaf.shape"), Symbol("leaf.scale"))
    @test length(params[Symbol("leaf.shape")]) == 240
end

@testitem "to_wren guards: empty rows, concrete fields, foreign chain, unavailable AD" setup = [
    ToyFixture, TuringFixture,
] begin
    using DistributionsInference, Distributions, Wren, ForwardDiff, Random
    using DistributionsInference: from_inference, to_wren
    using FlexiChains: FlexiChains

    data = [1.5, 2.0, 3.2]

    fixed_leaf = ToyGammaLeaf(2.0, 1.0)
    err_empty = try
        to_wren(fixed_leaf, data)
        nothing
    catch err
        err
    end
    @test err_empty isa ArgumentError
    @test occursin("estimates nothing", err_empty.msg)

    struct WrenConcreteLeaf
        shape::Float64
        scale::Float64
        shape_prior::Distribution
    end
    Distributions.logpdf(d::WrenConcreteLeaf, y::Real) = logpdf(
        Gamma(d.shape, d.scale), y
    )
    function DistributionsInference.parameter_rows(d::WrenConcreteLeaf)
        return [
            (
                name = :shape, value = d.shape,
                prior = d.shape_prior, support = (0.0, Inf),
            ),
            (
                name = :scale, value = d.scale,
                prior = nothing, support = (0.0, Inf),
            ),
        ]
    end
    function DistributionsInference.reconstruct_rows(
            d::WrenConcreteLeaf, x::AbstractVector
        )
        return WrenConcreteLeaf(x[1], d.scale, d.shape_prior)
    end

    concrete_leaf = WrenConcreteLeaf(2.0, 1.0, LogNormal(log(2.0), 0.2))
    concrete_err = try
        Wren.nuts(
            Random.default_rng(), to_wren(concrete_leaf, data),
            10, 1;
            adtype = Wren.AutoForwardDiff(), progress = false
        )
        nothing
    catch err
        err isa CompositeException ? only(err.exceptions).task.exception : err
    end
    @test concrete_err isa ArgumentError
    @test occursin("generically typed", concrete_err.msg)

    # Foreign FlexiChain{VarName} lacking @vn(θ) throws ArgumentError.
    foreign = FlexiChains.FlexiChain{Wren.VarName}(
        5, 1,
        Dict{FlexiChains.ParameterOrExtra{<:Wren.VarName}, Matrix}(
            FlexiChains.Parameter(Wren.@vn(other)) => reshape(
                collect(1.0:5.0), 5, 1
            ),
        )
    )
    leaf = TuringGammaLeaf(2.0, 1.5, LogNormal(log(2.0), 0.2))
    @test_throws ArgumentError from_inference(
        leaf, foreign; each = true
    )

    # Keywords are validated at entry; `Wren.nuts` options belong to
    # `Wren.nuts`.
    unknown = try
        to_wren(leaf, data; nchains = 2)
        nothing
    catch err
        err
    end
    @test unknown isa ArgumentError
    @test occursin("nchains", unknown.msg)
    @test occursin("loglik", unknown.msg)

    sampling = try
        to_wren(leaf, data, 10)
        nothing
    catch err
        err
    end
    @test sampling isa ArgumentError
    @test occursin("Wren.nuts", sampling.msg)
end

@testitem "to_wren: a with_priors wrapper builds a model and reads back a Gamma" begin
    using DistributionsInference, Distributions, Wren, ForwardDiff, Random

    data = rand(Random.Xoshiro(2), Gamma(2.0, 1.0), 50)
    template = with_priors(
        Gamma(2.0, 1.0); priors = Dict(:alpha => LogNormal(log(2.0), 0.3))
    )
    model = DistributionsInference.to_wren(template, data)
    chain = Wren.nuts(
        Random.Xoshiro(1), model, 20, 1;
        adtype = Wren.AutoForwardDiff(), progress = false
    )
    fitted = DistributionsInference.from_inference(
        template, chain, mean
    )
    draws = DistributionsInference.to_parameters(template, chain)
    @test fitted == Gamma(mean(draws.alpha), mean(draws.theta))
end

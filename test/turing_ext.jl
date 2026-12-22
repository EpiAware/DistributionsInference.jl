# DistributionsInference × DynamicPPL: `distribution_to_turing(obj, data)`
# builds a DynamicPPL model over a fittable object's estimated parameters, a
# light wrapper on the `distribution_to_logdensity` codec. The `VarName`-keyed
# readback lives in a separate extension over both DynamicPPL and FlexiChains,
# so the last items here cover that boundary.

@testsnippet TuringFixture begin
    using DistributionsInference, Distributions

    # `NUTS` evaluates `reconstruct_rows` at a `ForwardDiff.Dual`-valued flat
    # vector, so the estimated field's type must be generic; a concretely
    # `Float64` field (like `ToyFixture`'s `ToyGammaLeaf`) errors under `NUTS`.
    struct TuringGammaLeaf{S <: Real}
        shape::S
        scale::Float64
        shape_prior::Distribution
    end

    Distributions.logpdf(d::TuringGammaLeaf, y::Real) = logpdf(
        Gamma(d.shape, d.scale), y
    )

    function DistributionsInference.parameter_rows(d::TuringGammaLeaf)
        return [
            (
                name = :shape, value = d.shape,
                prior = d.shape_prior, support = (0.0, Inf),
            ),
            (
                name = :scale, value = d.scale, prior = nothing,
                support = (0.0, Inf),
            ),
        ]
    end

    function DistributionsInference.reconstruct_rows(
            d::TuringGammaLeaf, x::AbstractVector
        )
        return TuringGammaLeaf(x[1], d.scale, d.shape_prior)
    end

    # Two estimated parameters under a dotted row name:
    # `distribution_to_turing` must split it into DynamicPPL's nested `VarName`
    # segments the same way the readback rebuilds them. Independently typed for
    # the same AD reason as above.
    struct TwoParamLeaf{S <: Real, C <: Real}
        shape::S
        scale::C
    end

    Distributions.logpdf(d::TwoParamLeaf, y::Real) = logpdf(
        Gamma(d.shape, d.scale), y
    )

    function DistributionsInference.parameter_rows(d::TwoParamLeaf)
        return [
            (
                name = Symbol("leaf.shape"), value = d.shape,
                prior = LogNormal(log(2.0), 0.2), support = (0.0, Inf),
            ),
            (
                name = Symbol("leaf.scale"), value = d.scale,
                prior = LogNormal(log(1.0), 0.2), support = (0.0, Inf),
            ),
        ]
    end

    function DistributionsInference.reconstruct_rows(
            d::TwoParamLeaf, x::AbstractVector
        )
        return TwoParamLeaf(x[1], x[2])
    end

    # A leaf whose sole estimated row has no prior of its own and is scored
    # through `extra_logprior`.
    struct NoPriorLeaf
        shape::Float64
        scale::Float64
    end

    Distributions.logpdf(d::NoPriorLeaf, y::Real) = logpdf(
        Gamma(d.shape, d.scale), y
    )

    function DistributionsInference.parameter_rows(d::NoPriorLeaf)
        return [
            (
                name = :shape, value = d.shape, prior = nothing,
                support = (0.0, Inf),
            ),
            (
                name = :scale, value = d.scale, prior = nothing,
                support = (0.0, Inf),
            ),
        ]
    end
    DistributionsInference.estimated_rows(d::NoPriorLeaf) = [
        DistributionsInference.parameter_rows(d)[1],
    ]
    DistributionsInference.flat_dimension(::NoPriorLeaf) = 1
    function DistributionsInference.reconstruct_rows(
            d::NoPriorLeaf, x::AbstractVector
        )
        return NoPriorLeaf(x[1], d.scale)
    end
    function DistributionsInference.extra_logprior(::NoPriorLeaf, r, x, ::Any)
        return -0.5 * r.shape^2
    end
end

@testsnippet ExtraLogpriorFixture begin
    using DistributionsInference, Distributions

    # An object-dependent `extra_logprior` term threaded through
    # `distribution_to_turing`: `mu` is the one estimated row; `a`/`b` are
    # fixed, but their `extra_logprior` term depends on the RECONSTRUCTED `mu`.
    struct PooledPairLeaf
        a::Float64
        b::Float64
        mu::Float64
    end

    Distributions.logpdf(p::PooledPairLeaf, y::Real) = logpdf(
        Normal(p.mu, 1.0), y
    )

    function DistributionsInference.parameter_rows(p::PooledPairLeaf)
        return [
            (
                name = :mu, value = p.mu, prior = Normal(0.0, 1.0),
                support = (-Inf, Inf),
            ),
            (name = :a, value = p.a, prior = nothing, support = (-Inf, Inf)),
            (name = :b, value = p.b, prior = nothing, support = (-Inf, Inf)),
        ]
    end

    function DistributionsInference.reconstruct_rows(
            p::PooledPairLeaf, x::AbstractVector
        )
        return PooledPairLeaf(p.a, p.b, x[1])
    end

    function DistributionsInference.extra_logprior(
            p::PooledPairLeaf, r, x, ::Any
        )
        return logpdf(Normal(r.mu, 1.0), r.a) + logpdf(Normal(r.mu, 1.0), r.b)
    end
end

@testitem "distribution_to_turing extension loads under DynamicPPL alone" begin
    using DistributionsInference, DynamicPPL
    @test Base.get_extension(
        DistributionsInference,
        :DistributionsInferenceDynamicPPLExt
    ) !== nothing
end

@testitem "distribution_to_turing: model log-density equals the engine's logdensity" setup = [ToyFixture] begin
    using DistributionsInference, Distributions, DynamicPPL

    scale = 1.5
    leaf = ToyGammaLeaf(2.0, scale, LogNormal(log(2.0), 0.2))
    data = [1.5, 2.0, 3.2, 2.8, 1.9]

    model = DistributionsInference.distribution_to_turing(leaf, data)
    prob = DistributionsInference.distribution_to_logdensity(leaf, data)
    x = [2.3]

    # Conditioning the `~` site at its readback name scores the same total
    # that `logdensity` sums.
    cm = DynamicPPL.condition(model, @varname(d.shape) => x[1])
    @test DynamicPPL.logjoint(cm, DynamicPPL.VarInfo(cm)) ≈
        DistributionsInference.logdensity(prob, x)
end

@testitem "distribution_to_turing: model log-density equals logdensity with a nonzero extra_logprior" setup = [ExtraLogpriorFixture] begin
    using DistributionsInference, Distributions, DynamicPPL

    leaf = PooledPairLeaf(0.2, -0.1, 0.0)
    data = [0.5, -0.3, 1.1]

    model = DistributionsInference.distribution_to_turing(leaf, data)
    prob = DistributionsInference.distribution_to_logdensity(leaf, data)
    x = [0.7]

    # A nonzero `extra_logprior` exercises the `@addlogprob!` term the
    # equality guarantee depends on, not just the per-row-prior + likelihood
    # terms the single-site test above covers.
    rebuilt = DistributionsInference.reconstruct_rows(leaf, x)
    @test DistributionsInference.extra_logprior(leaf, rebuilt, x, nothing) !=
        0.0

    cm = DynamicPPL.condition(model, @varname(d.mu) => x[1])
    @test DynamicPPL.logjoint(cm, DynamicPPL.VarInfo(cm)) ≈
        DistributionsInference.logdensity(prob, x)
end

@testitem "distribution_to_turing: model log-density equals logdensity with 2 estimated parameters" setup = [TuringFixture] begin
    using DistributionsInference, Distributions, DynamicPPL, ForwardDiff
    using LogDensityProblems

    leaf = TwoParamLeaf(2.0, 1.0)
    data = [1.5, 2.0, 3.2, 2.8, 1.9]

    model = DistributionsInference.distribution_to_turing(leaf, data)
    prob = DistributionsInference.distribution_to_logdensity(leaf, data)
    x = [2.3, 1.1]

    # Both `~` sites conditioned at once: exact equality for a multi-site
    # model, which the NUTS round-trip below does not check.
    cm = DynamicPPL.condition(
        model, @varname(d.leaf.shape) => x[1], @varname(d.leaf.scale) => x[2]
    )
    @test DynamicPPL.logjoint(cm, DynamicPPL.VarInfo(cm)) ≈
        DistributionsInference.logdensity(prob, x)

    # The same equality through `LogDensityProblems`, the interface a
    # gradient-based sampler reaches, and then at the DERIVATIVE level. The AD
    # matrix in `test/ADFixtures` takes both targets' references from
    # ForwardDiff separately, so nothing there would notice the turing model
    # drifting from the codec (a dropped `~` site, say); this comparison is
    # what pins the two gradients together.
    ldf = DynamicPPL.LogDensityFunction(model)
    @test LogDensityProblems.logdensity(ldf, x) ≈
        DistributionsInference.logdensity(prob, x)
    @test ForwardDiff.gradient(
        θ -> LogDensityProblems.logdensity(ldf, θ), x
    ) ≈ ForwardDiff.gradient(
        θ -> DistributionsInference.logdensity(prob, θ), x
    )
end

@testitem "distribution_to_turing: a fixed parameter among AD ones still takes a gradient" setup = [TuringFixture] begin
    using DistributionsInference, Distributions, DynamicPPL, ForwardDiff
    using LogDensityProblems

    leaf = TwoParamLeaf(2.0, 1.0)
    data = [1.5, 2.0, 3.2, 2.8, 1.9]
    model = DistributionsInference.distribution_to_turing(leaf, data)
    prob = DistributionsInference.distribution_to_logdensity(leaf, data)

    # `shape` is fixed to a plain float while `scale` carries the AD number
    # type, so the parameter vector mixes the two.
    fixed = DynamicPPL.fix(model, @varname(d.leaf.shape) => 2.0)
    ldf = DynamicPPL.LogDensityFunction(fixed)
    target(s) = DistributionsInference.logdensity(prob, [2.0, s[1]])
    @test ForwardDiff.gradient(
        θ -> LogDensityProblems.logdensity(ldf, θ), [1.1]
    ) ≈ ForwardDiff.gradient(target, [1.1])
end

@testitem "distribution_to_turing round-trip: VarName chain reads back through inference_to_distribution" setup = [TuringFixture] begin
    using DistributionsInference, Distributions, DynamicPPL, Random
    using DynamicPPL: VarName, @varname
    using FlexiChains: FlexiChains, FlexiChain

    scale = 1.5
    leaf = TuringGammaLeaf(2.0, scale, LogNormal(log(2.0), 0.2))
    data = [1.5, 2.0, 3.2, 2.8, 1.9]

    model = DistributionsInference.distribution_to_turing(leaf, data)
    vi = DynamicPPL.VarInfo(model)
    @test Set(string.(keys(vi))) == Set(["d.shape"])

    draws = rand(Random.Xoshiro(1), LogNormal(log(2.0), 0.2), 200)
    chain = FlexiChain{VarName}(
        200, 1,
        Dict{FlexiChains.ParameterOrExtra{<:VarName}, Matrix}(
            FlexiChains.Parameter(@varname(d.shape)) => reshape(draws, 200, 1)
        )
    )

    fitted = DistributionsInference.inference_to_distribution(leaf, chain, mean)
    @test fitted.scale == scale
    @test fitted.shape ≈ mean(draws)

    all_fitted = DistributionsInference.inference_to_distribution(
        leaf, chain; each = true
    )
    @test length(all_fitted) == 200
    @test mean(f -> f.shape, all_fitted) ≈ fitted.shape
end

@testitem "distribution_to_turing round-trip: 2 estimated parameters with dotted names" setup = [TuringFixture] begin
    using DistributionsInference, Distributions, DynamicPPL, Random
    using DynamicPPL: VarName, @varname
    using FlexiChains: FlexiChains, FlexiChain

    leaf = TwoParamLeaf(2.0, 1.0)
    data = [1.5, 2.0, 3.2, 2.8, 1.9]
    model = DistributionsInference.distribution_to_turing(leaf, data)
    vi = DynamicPPL.VarInfo(model)

    vns = Set(string.(keys(vi)))
    @test "d.leaf.shape" in vns
    @test "d.leaf.scale" in vns

    rng = Random.Xoshiro(3)
    s_draws = rand(rng, LogNormal(log(2.0), 0.2), 50)
    k_draws = rand(rng, LogNormal(0.0, 0.2), 50)
    chain = FlexiChain{VarName}(
        50, 1,
        Dict{FlexiChains.ParameterOrExtra{<:VarName}, Matrix}(
            FlexiChains.Parameter(@varname(d.leaf.shape)) => reshape(
                s_draws, 50, 1
            ),
            FlexiChains.Parameter(@varname(d.leaf.scale)) => reshape(
                k_draws, 50, 1
            ),
        )
    )

    fitted = DistributionsInference.inference_to_distribution(leaf, chain, mean)
    @test fitted.shape ≈ mean(s_draws)
    @test fitted.scale ≈ mean(k_draws)

    all_fitted = DistributionsInference.inference_to_distribution(
        leaf, chain; each = true
    )
    @test length(all_fitted) == 50

    # A chain read back at the wrong prefix errors rather than silently
    # matching nothing.
    @test_throws ArgumentError DistributionsInference.inference_to_distribution(
        leaf, chain, mean; prefix = :wrong
    )
end

@testitem "distribution_to_turing: a 0-estimated object is refused, and so is its readback" setup = [ToyFixture] begin
    using DistributionsInference, Distributions, DynamicPPL
    using DynamicPPL: VarName
    using FlexiChains: FlexiChains, FlexiChain

    fixed_leaf = ToyGammaLeaf(2.0, 1.0)
    data = [1.5, 2.0, 3.2]
    @test DistributionsInference.flat_dimension(fixed_leaf) == 0
    err = try
        DistributionsInference.distribution_to_turing(fixed_leaf, data)
        nothing
    catch e
        e
    end
    @test err isa ArgumentError
    @test occursin("estimates nothing", err.msg)

    chain = FlexiChain{VarName}(
        50, 1,
        Dict{FlexiChains.ParameterOrExtra{<:VarName}, Matrix}()
    )
    @test_throws ArgumentError DistributionsInference.inference_to_distribution(
        fixed_leaf, chain, mean
    )
    @test_throws ArgumentError DistributionsInference.inference_to_distribution(
        fixed_leaf, chain; each = true
    )
    @test_throws ArgumentError DistributionsInference.inference_to_parameters(
        fixed_leaf, chain
    )
end

@testitem "distribution_to_turing: the concrete-field guard fires at the turing call site too" begin
    using DistributionsInference, Distributions, DynamicPPL, ForwardDiff
    using LogDensityProblems

    # DI#48's guard runs at BOTH call sites: `logdensity` (covered in
    # `test/protocol.jl`) and the turing model built here. Only the second
    # sees a `Vector{Real}` whose elements are tracer numbers while the
    # container's own eltype says nothing, which is exactly why the check is
    # per element rather than on the container. Without the guard a
    # gradient-based sampler on this model dies with an opaque `MethodError`
    # from `TuringConcreteLeaf`'s own inner constructor.
    struct TuringConcreteLeaf
        shape::Float64
        scale::Float64
    end

    function Distributions.logpdf(d::TuringConcreteLeaf, y::Real)
        return logpdf(Gamma(d.shape, d.scale), y)
    end

    function DistributionsInference.parameter_rows(d::TuringConcreteLeaf)
        return [
            (
                name = :shape, value = d.shape,
                prior = LogNormal(log(2.0), 0.2), support = (0.0, Inf),
            ),
            (
                name = :scale, value = d.scale, prior = nothing,
                support = (0.0, Inf),
            ),
        ]
    end

    function DistributionsInference.reconstruct_rows(
            d::TuringConcreteLeaf, x::AbstractVector
        )
        return TuringConcreteLeaf(x[1], d.scale)
    end

    leaf = TuringConcreteLeaf(2.0, 1.0)
    data = [1.5, 2.0, 3.2]
    model = DistributionsInference.distribution_to_turing(leaf, data)
    ldf = DynamicPPL.LogDensityFunction(model)

    # Ordinary (non-AD) evaluation is unaffected: the model still scores the
    # same total the codec does at the same point.
    x = [2.5]
    prob = DistributionsInference.distribution_to_logdensity(leaf, data)
    @test LogDensityProblems.logdensity(ldf, x) ≈
        DistributionsInference.logdensity(prob, x)

    # A gradient threads `Dual`s through the model's `Vector{Real}`, where
    # the guard raises its named `ArgumentError`.
    err = try
        ForwardDiff.gradient(
            θ -> LogDensityProblems.logdensity(ldf, θ), x
        )
        nothing
    catch caught
        caught
    end
    @test err isa ArgumentError
    @test occursin("shape", err.msg)
    @test occursin("TuringConcreteLeaf", err.msg)
    @test occursin("generically typed", err.msg)
end

@testitem "distribution_to_turing: a row scored by extra_logprior is a site" setup = [TuringFixture] begin
    using DistributionsInference, DynamicPPL

    leaf = NoPriorLeaf(2.0, 1.0)
    data = [1.5, 2.0, 3.2]
    model = DistributionsInference.distribution_to_turing(leaf, data)
    prob = DistributionsInference.distribution_to_logdensity(leaf, data)
    cm = DynamicPPL.condition(model, @varname(d.shape) => 2.3)
    @test DynamicPPL.logjoint(cm, DynamicPPL.VarInfo(cm)) ≈
        DistributionsInference.logdensity(prob, [2.3])
end

@testitem "inference_to_distribution: the VarName empty-chain shortcut guards on the chain, not obj" setup = [
    ToyFixture, TuringFixture,
] begin
    using DistributionsInference, Distributions, DynamicPPL
    using DynamicPPL: VarName, @varname
    using FlexiChains: FlexiChains
    using Statistics: mean

    # (a) `obj` estimates nothing but the chain carries a parameter: refused
    # rather than silently swallowed.
    fixed_leaf = ToyGammaLeaf(2.0, 1.0)
    mismatched_chain = FlexiChains.FlexiChain{VarName}(
        3, 1,
        Dict{FlexiChains.ParameterOrExtra{<:VarName}, Matrix}(
            FlexiChains.Parameter(@varname(d.shape)) => reshape(
                [1.0, 2.0, 3.0], 3, 1
            )
        )
    )
    @test_throws ArgumentError DistributionsInference.inference_to_distribution(
        fixed_leaf, mismatched_chain, mean
    )

    # (b) `obj` estimates a parameter but the chain is genuinely empty: must
    # raise the ordinary "not found in chain" mismatch rather than
    # stack-overflowing inside `FlexiChains.map_parameters`.
    leaf = TuringGammaLeaf(2.0, 1.5, LogNormal(log(2.0), 0.2))
    empty_chain = FlexiChains.FlexiChain{VarName}(
        5, 1,
        Dict{FlexiChains.ParameterOrExtra{<:VarName}, Matrix}()
    )
    @test_throws ArgumentError DistributionsInference.inference_to_distribution(
        leaf, empty_chain, mean
    )
end

@testitem "the DynamicPPL x FlexiChains readback extension loads" begin
    using DistributionsInference, DynamicPPL
    using FlexiChains: FlexiChains

    @test Base.get_extension(
        DistributionsInference,
        :DistributionsInferenceDynamicPPLReadbackExt
    ) !== nothing
end

@testitem "distribution_to_turing works with just `using DynamicPPL`" begin
    using DistributionsInference

    # `FlexiChains` is a hard dependency, so it is always in the session once
    # `DistributionsInference` is; a caller sampling with Turing needs to
    # `using DynamicPPL` (to trigger the readback's `VarName` dispatch) but
    # never has to `using FlexiChains` explicitly. Sibling items load
    # `DynamicPPL` here, so this needs a fresh process to check the caller's
    # `using` list alone is enough.
    script = """
    using DistributionsInference, Distributions, DynamicPPL

    Base.get_extension(
        DistributionsInference,
        :DistributionsInferenceDynamicPPLReadbackExt) !== nothing ||
        error("the DynamicPPL x FlexiChains extension did not load")

    struct AloneLeaf{S <: Real}
        shape::S
        scale::Float64
    end

    Distributions.logpdf(d::AloneLeaf, y::Real) = logpdf(
        Gamma(d.shape, d.scale), y)

    function DistributionsInference.parameter_rows(d::AloneLeaf)
        return [(name = :shape, value = d.shape,
                prior = LogNormal(log(2.0), 0.2), support = (0.0, Inf)),
            (name = :scale, value = d.scale, prior = nothing,
                support = (0.0, Inf))]
    end

    function DistributionsInference.reconstruct_rows(
            d::AloneLeaf, x::AbstractVector)
        return AloneLeaf(x[1], d.scale)
    end

    leaf = AloneLeaf(2.0, 1.5)
    model = DistributionsInference.distribution_to_turing(leaf, [1.5, 2.0, 3.2])
    vi = DynamicPPL.VarInfo(model)
    isfinite(DynamicPPL.logjoint(model, vi)) ||
        error("the model's log-joint is not finite")
    print("as-turing-alone-ok")
    """

    out = IOBuffer()
    cmd = `$(Base.julia_cmd()) --project=$(Base.active_project())
           --startup-file=no -e $script`
    ok = success(pipeline(cmd; stdout = out, stderr = out))
    output = String(take!(out))
    ok || println(output)
    @test ok
    @test occursin("as-turing-alone-ok", output)
end

@testitem "inference_to_distribution(s): VarName-keyed chain dispatch" begin
    using DistributionsInference, Distributions, DynamicPPL, Random
    using DynamicPPL: VarName, @varname
    using FlexiChains: FlexiChains, FlexiChain

    # `reconstruct_rows` returns a `Gamma` directly, so this exercises the
    # MixtureModel/plug-in paths (unlike `TuringFixture`'s leaves, which
    # reconstruct_rows back to their own wrapper type).
    struct TuringGammaDist{S <: Real}
        shape::S
        scale::Float64
        shape_prior::Distribution
    end

    Distributions.logpdf(d::TuringGammaDist, y::Real) = logpdf(
        Gamma(d.shape, d.scale), y
    )

    function DistributionsInference.parameter_rows(d::TuringGammaDist)
        return [
            (
                name = :shape, value = d.shape,
                prior = d.shape_prior, support = (0.0, Inf),
            ),
            (
                name = :scale, value = d.scale, prior = nothing,
                support = (0.0, Inf),
            ),
        ]
    end

    function DistributionsInference.reconstruct_rows(
            d::TuringGammaDist, x::AbstractVector
        )
        return Gamma(x[1], d.scale)
    end

    scale = 1.5
    leaf = TuringGammaDist(2.0, scale, LogNormal(log(2.0), 0.2))
    draws = rand(Random.Xoshiro(5), LogNormal(log(2.0), 0.2), 200)
    chain = FlexiChain{VarName}(
        200, 1,
        Dict{FlexiChains.ParameterOrExtra{<:VarName}, Matrix}(
            FlexiChains.Parameter(@varname(d.shape)) => reshape(draws, 200, 1)
        )
    )

    dists = DistributionsInference.inference_to_distribution(
        leaf, chain; each = true
    )
    @test length(dists) == 200
    @test all(d -> d isa Gamma, dists)

    mm = DistributionsInference.inference_to_distribution(leaf, chain)
    @test mm isa MixtureModel
    @test mean(mm) ≈ mean(mean.(dists))

    plugin = DistributionsInference.inference_to_distribution(leaf, chain, mean)
    @test plugin isa Gamma
    @test plugin.α ≈ mean(d -> d.α, dists)

    # The readback dispatches through the VarName-keyed methods.
    @test length(
        DistributionsInference.inference_to_distribution(
            leaf, chain; each = true
        )
    ) == 200
    fitted = DistributionsInference.inference_to_distribution(leaf, chain)
    @test mean(fitted) ≈ mean(mm)

    # A chain read back at the wrong prefix errors rather than silently
    # matching nothing.
    @test_throws ArgumentError DistributionsInference.inference_to_distribution(
        leaf, chain; prefix = :wrong
    )
end

@testitem "distribution_to_turing: model building respects prefix and loglik" setup = [
    TuringFixture,
] begin
    using DistributionsInference, Distributions, DynamicPPL

    scale = 1.5
    leaf = TuringGammaLeaf(2.0, scale, LogNormal(log(2.0), 0.2))
    data = [1.5, 2.0, 3.2, 2.8, 1.9]

    model = distribution_to_turing(leaf, data)
    @test model isa DynamicPPL.Model
    @test Set(string.(keys(DynamicPPL.VarInfo(model)))) == Set(["d.shape"])

    prefixed = distribution_to_turing(leaf, data; prefix = :custom)
    @test Set(string.(keys(DynamicPPL.VarInfo(prefixed)))) == Set(
        ["custom.shape"]
    )

    # Sampling belongs to Turing: a sampler positional or `nchains` keyword is
    # not part of this verb, and the keyword error names the valid set.
    err = try
        distribution_to_turing(leaf, data; nchains = 2)
        nothing
    catch e
        e
    end
    @test err isa ArgumentError
    @test occursin("nchains", err.msg)
    @test occursin("prefix", err.msg)
    @test occursin("loglik", err.msg)
    sampling = try
        distribution_to_turing(leaf, data, :nuts, 10)
        nothing
    catch e
        e
    end
    @test sampling isa ArgumentError
    @test occursin("sample", sampling.msg)
end

@testitem "distribution_to_turing: fix and condition work without NamedDist and with FlexiChain{VarName}" setup = [
    TuringFixture,
] begin
    using DistributionsInference, Distributions, DynamicPPL
    using DynamicPPL: VarName, @varname

    leaf = TwoParamLeaf(2.0, 1.0)
    data = [1.5, 2.0, 3.2, 2.8, 1.9]
    model = distribution_to_turing(leaf, data)

    # Fixing one parameter removes it from the sampled VarInfo while keeping
    # the remaining site and scoring only the unfixed prior + data
    # log-likelihood.
    fixed_scale = 1.25
    fm = DynamicPPL.fix(model, @varname(d.leaf.scale) => fixed_scale)
    x_shape = 2.4
    cm = DynamicPPL.condition(fm, @varname(d.leaf.shape) => x_shape)
    expected = logpdf(LogNormal(log(2.0), 0.2), x_shape) +
        sum(y -> logpdf(Gamma(x_shape, fixed_scale), y), data)
    @test DynamicPPL.logjoint(cm, DynamicPPL.VarInfo(cm)) ≈ expected
end

@testitem "distribution_to_turing: a short Turing NUTS sample reads back through inference_to_distribution" setup = [TuringFixture] begin
    using DistributionsInference, Distributions, DynamicPPL, Turing, Random
    using FlexiChains: FlexiChains, FlexiChain

    leaf = TuringGammaLeaf(2.0, 1.5, LogNormal(log(2.0), 0.2))
    data = [1.5, 2.0, 3.2, 2.8, 1.9]
    model = DistributionsInference.distribution_to_turing(leaf, data)

    Random.seed!(1)
    chain = sample(
        model, NUTS(), 50; chain_type = FlexiChain{VarName}, progress = false
    )
    @test chain isa FlexiChain{VarName}
    @test FlexiChains.niters(chain) == 50

    fitted = DistributionsInference.inference_to_distribution(leaf, chain, mean)
    @test fitted.scale == 1.5
    @test fitted.shape > 0

    # The leaf is not a `Distribution`, so a mixture over draws is refused.
    @test_throws ArgumentError DistributionsInference.inference_to_distribution(
        leaf, chain
    )
    each = DistributionsInference.inference_to_distribution(
        leaf, chain; each = true
    )
    @test length(each) == 50

    # `Turing`'s default chain type is not a `FlexiChain`, and is refused.
    default_chain = sample(model, NUTS(), 20; progress = false)
    @test_throws ArgumentError DistributionsInference.inference_to_distribution(
        leaf, default_chain, mean
    )
end

@testitem "distribution_to_turing: a with_priors wrapper scores the overridden prior" begin
    using DistributionsInference, Distributions, DynamicPPL

    data = [1.5, 2.0, 3.2, 2.8, 1.9]
    template = with_priors(
        Gamma(2.0, 1.0); priors = Dict(:alpha => LogNormal(log(3.0), 0.1))
    )
    model = DistributionsInference.distribution_to_turing(template, data)
    prob = DistributionsInference.distribution_to_logdensity(template, data)
    x = [2.4, 1.1]
    cm = DynamicPPL.condition(
        model, @varname(d.alpha) => x[1], @varname(d.theta) => x[2]
    )
    @test DynamicPPL.logjoint(cm, DynamicPPL.VarInfo(cm)) ≈
        DistributionsInference.logdensity(prob, x)
end

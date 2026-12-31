# `to_wren` builds a Wren model with a variable for each estimated row.

@testitem "a Wren model scores what logdensity does" setup = [Fits] begin
    using Wren

    weighted(obj, records) = sum(w * logpdf(obj, y) for (y, w) in records)
    records = [(1.5, 2.0), (2.0, 5.0), (3.2, 1.0)]
    one = Wren.@vnt begin
        θ.shape := 2.5
    end
    two = Wren.@vnt begin
        θ.leaf.shape := 2.1
        θ.leaf.scale := 1.3
    end
    for (obj, data, values, x, kwargs) in (
            (leaf, data, one, [2.5], (;)),
            (NoPriorLeaf(2.0, 1.0), data, one, [2.5], (;)),
            (two_leaf, data, two, [2.1, 1.3], (;)),
            (leaf, records, one, [2.5], (; loglik = weighted)),
        )
        model = to_wren(obj, data; kwargs...)
        @test model isa Wren.WrenCore.Model
        @test Wren.logjoint(model, values) ≈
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
    law = to_parameter_distribution(template, chain)
    @test InferenceAdapters.parameter_names(law) == [:shape]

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

@testitem "a Wren fit starts from values of the user's own" setup = [Fits] begin
    using ForwardDiff, Random, Wren

    # Half the draws of these priors do not allow the data.
    law = InferenceAdapters.uncertain(
        Uniform, :a => Normal(0.0, 3.0), :b => Uniform(0.0, 6.0)
    )
    model = to_wren(law, [0.6, 2.9])
    sample_from(init) = Wren.nuts(
        Xoshiro(1), model, 10, 2;
        adtype = Wren.AutoForwardDiff(), init, progress = false
    )
    start = Wren.@vnt begin
        θ.a := 0.1
        θ.b := 4.0
    end
    for init in (start, Xoshiro(1))
        fits = from_inference(law, sample_from(init); each = true)
        @test length(fits) == 20
        @test all(d -> d.a < 0.6 && d.b > 2.9, fits)
    end
end

# A part of a larger model extends functions that Wren does not make public. If
# one goes, the extension may not load, so its file is read here and not used.
@testitem "Wren still has the functions a part of a model needs" begin
    using Wren: Wren

    homes = Dict(
        "WrenCore" => parentmodule(Wren.VecModel),
        "VarNames" => parentmodule(Wren.VarName)
    )
    path = joinpath(
        dirname(@__DIR__), "ext", "InferenceAdaptersWrenExt.jl"
    )
    code = join(filter(!startswith("#") ∘ lstrip, readlines(path)), "\n")
    used = unique(
        (String(m[1]), Symbol(m[2]))
            for m in eachmatch(r"\b(WrenCore|VarNames)\.(\w+!*)", code)
    )
    @test ("WrenCore", :evaluate_submodel) in used
    # A function that was renamed goes by the name that this version has.
    renamed = [
        (Symbol(m[1]), Symbol(m[2]))
            for m in eachmatch(r"_either\(:(\w+), :(\w+)\)", code)
    ]
    @test length(renamed) == 2
    gone = [
        [
            "$home.$name" for (home, name) in used
                if !isdefined(homes[home], name)
        ];
        [
            "WrenCore.$new" for (new, old) in renamed
                if !any(name -> isdefined(homes["WrenCore"], name), (new, old))
        ]
    ]
    isempty(gone) || error(
        "this version of Wren no longer has $(join(gone, ", ")), which " *
            "`to_wren(obj)` uses in $path. Change that file to what replaced " *
            "them, or lower the Wren compat bound."
    )
    @test isempty(gone)
end

@testitem "a Wren model copies what it is given, and nothing else" setup =
    [Fits] begin
    using Random: AbstractRNG
    using Wren

    # A change to the data or the object after the model is built.
    struct Offset{V}
        by::V
        rate::Float64
    end
    InferenceAdapters.parameter_rows(d::Offset) =
        [row(:rate, d.rate, LogNormal())]
    InferenceAdapters.reconstruct_rows(d::Offset, x::AbstractVector) =
        Offset(d.by, x[1])
    Distributions.logpdf(d::Offset, y::Real) =
        logpdf(Normal(d.by[1], d.rate), y)
    obj, y, scale = Offset([1.0], 2.0), [1.5, 2.0], [1.0]
    loglik = let scale = scale
        (d, y) -> scale[1] * sum(v -> logpdf(d, v), y)
    end
    values = Wren.@vnt begin
        θ.rate := 1.3
    end
    model = to_wren(obj, y; loglik)
    before = Wren.logjoint(model, values)
    obj.by[1], y[1], scale[1] = 5.0, -4.0, 3.0
    @test Wren.logjoint(model, values) == before

    # Julia can take minutes to compile a copy of the model's own tuples, which
    # have a type for each parameter, once a plotting package is loaded.
    struct NotCopied <: ContinuousUnivariateDistribution
        held::Vector{Float64}
    end
    Distributions.minimum(::NotCopied) = -Inf
    Distributions.maximum(::NotCopied) = Inf
    Distributions.logpdf(::NotCopied, x::Real) = logpdf(Normal(), x)
    Base.rand(rng::AbstractRNG, ::NotCopied) = randn(rng)
    Base.deepcopy_internal(::NotCopied, ::IdDict) = error("a prior was copied")
    struct Plain end
    InferenceAdapters.parameter_rows(::Plain) =
        [row(:mean, 0.0, NotCopied([1.0]), (-Inf, Inf))]
    InferenceAdapters.reconstruct_rows(::Plain, x::AbstractVector) =
        Normal(x[1], 1.0)
    @test to_wren(Plain(), data) isa parentmodule(Wren.VecModel).Model
    part = to_wren(Plain())
    Wren.@wren function larger(part)
        law = inner ~ part
        return law
    end
    @test larger(part) isa parentmodule(Wren.VecModel).Model
end

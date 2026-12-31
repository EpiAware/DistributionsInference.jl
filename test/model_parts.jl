# An object as a part of a larger Turing or Wren model, and the parameters of
# one part read back from the chain of the whole model.

@testmodule Parts begin
    using ComposedDistributions: sequential, uncertain
    using Distributions, InferenceAdapters
    using InferenceAdapters: parameter_rows, reconstruct_rows
    using LinearAlgebra: dot

    # Fitted values, as a formula gives: a row of numbers beside a single one.
    struct Effects
        x::Matrix{Float64}
    end
    InferenceAdapters.parameter_rows(::Effects) = [
        (
            name = Symbol("place.z"), value = [0.1, 0.2],
            prior = product_distribution([Normal(), Normal()]),
            support = (-Inf, Inf),
        ),
        (
            name = Symbol("place.σ"), value = 0.5, prior = Exponential(1.0),
            support = (0.0, Inf),
        ),
    ]
    function InferenceAdapters.reconstruct_rows(
            e::Effects, x::AbstractVector
        )
        return [
            exp(x[3] * dot(view(e.x, i, :), view(x, 1:2)))
                for i in axes(e.x, 1)
        ]
    end
    effects = Effects([1.0 0.0; 0.0 1.0; 1.0 1.0])
    counts = [2, 1, 4]
    delay = uncertain(sequential(:a => Gamma(2.0, 1.0), :b => LogNormal()))
    record = [1.0, 2.5]

    # What each larger model below scores, written by hand.
    function joint(z, σ, tree, share)
        rate = exp.(σ .* effects.x * z)
        a, b = Gamma(tree[1], tree[2]), LogNormal(tree[3], tree[4])
        rows = [parameter_rows(effects); parameter_rows(delay)]
        return sum(logpdf.([r.prior for r in rows], Any[z, σ, tree...])) +
            logpdf(Beta(2.0, 2.0), share) +
            sum(logpdf.(Poisson.(share .* rate), counts)) +
            logpdf(a, record[1]) + logpdf(b, record[2])
    end
    names = [
        "effect.place.z", "effect.place.σ", "delay.a.alpha", "delay.a.theta",
        "delay.b.mu", "delay.b.sigma", "share",
    ]
    export effects, delay, counts, record, joint, names
end

@testitem "parts of a larger Turing model" setup = [Fits, Parts] begin
    using Bijectors, DynamicPPL, Random, Turing
    using FlexiChains: FlexiChain

    @model function larger(effect_part, delay_part, counts, record)
        effect ~ to_submodel(effect_part)
        delay ~ to_submodel(delay_part)
        share ~ Beta(2.0, 2.0)
        for i in eachindex(counts)
            counts[i] ~ Poisson(share * effect[i])
        end
        DynamicPPL.@addlogprob! logpdf(delay, record)
    end
    model = larger(to_turing(effects), to_turing(delay), counts, record)
    vi = VarInfo(model)
    @test string.(keys(vi)) == Parts.names
    z, σ, tree, share = [0.3, -0.2], 0.7, [2.0, 1.1, 0.4, 0.8], 0.6
    given = DynamicPPL.condition(
        model, @varname(effect.place.z) => z, @varname(effect.place.σ) => σ,
        @varname(delay.a.alpha) => tree[1], @varname(delay.a.theta) => tree[2],
        @varname(delay.b.mu) => tree[3], @varname(delay.b.sigma) => tree[4],
        @varname(share) => share
    )
    @test DynamicPPL.logjoint(given, VarInfo(given)) ≈
        joint(z, σ, tree, share)
    @test isempty(keys(VarInfo(given)))
    fixed = DynamicPPL.fix(model, @varname(effect.place.σ) => σ)
    @test !(@varname(effect.place.σ) in keys(VarInfo(fixed)))

    # Without a name of its own, and on its own, it draws from the priors.
    @test string.(keys(VarInfo(to_turing(effects)))) == ["place.z", "place.σ"]
    @test to_turing(effects)() isa Vector{Float64}

    chain = sample(
        Xoshiro(1), model, NUTS(), 20;
        chain_type = FlexiChain{VarName}, progress = false
    )
    rates = from_inference(effects, chain; prefix = :effect, each = true)
    @test length(rates) == 20
    @test from_inference(effects, chain; each = true) == rates
    draws = to_parameters(delay, chain; prefix = :delay)
    @test keys(draws) ==
        Tuple(row.name for row in estimated_rows(delay))
    @test to_parameters(delay, chain) == draws
    law = to_parameter_distribution(delay, chain; prefix = :delay)
    @test InferenceAdapters.parameter_names(law) ==
        names_of(estimated_rows(delay))
end

@testitem "parts of a larger Wren model" setup = [Fits, Parts] begin
    using Random, Wren
    using Wren: @addloglikelihood, @vn, @wren

    @wren function larger(effect_part, delay_part, counts, record)
        rate = effect ~ effect_part
        law = delay ~ delay_part
        share ~ Beta(2.0, 2.0)
        for i in eachindex(counts)
            @addloglikelihood logpdf(Poisson(share * rate[i]), counts[i])
        end
        @addloglikelihood logpdf(law, record)
    end
    model = larger(to_wren(effects), to_wren(delay), counts, record)
    z, σ, tree, share = [0.3, -0.2], 0.7, [2.0, 1.1, 0.4, 0.8], 0.6
    values = Wren.@vnt begin
        effect.place.z := z
        effect.place.σ := σ
        delay.a.alpha := tree[1]
        delay.a.theta := tree[2]
        delay.b.mu := tree[3]
        delay.b.sigma := tree[4]
        share := share
    end
    result = Wren.simulate(model, values)
    @test string.(keys(Wren.parameters(result))) == Parts.names
    @test Wren.logjoint(result) ≈ joint(z, σ, tree, share)

    # A value the larger model conditions on is scored and not drawn.
    given = model | (; effect = (; place = (; σ = σ)))
    result = Wren.simulate(given, values)
    @test !(@vn(effect.place.σ) in keys(Wren.parameters(result)))
    @test Wren.logjoint(result) ≈ joint(z, σ, tree, share)

    # The variable itself holds the draws, for a model that reads them.
    @wren function reads(part)
        rate = effect ~ part
        return rate, effect[@vn(place.σ)]
    end
    rate, drawn = Wren.return_value(
        Wren.simulate(reads(to_wren(effects)), values)
    )
    @test drawn == σ
    @test rate ≈ exp.(σ .* effects.x * z)
    @test sprint(show, to_wren(gamma_leaf)) == "to_wren($gamma_leaf)"

    chain = Wren.nuts(
        Xoshiro(1), model, 20, 1;
        adtype = Wren.AutoForwardDiff(), progress = false
    )
    rates = from_inference(effects, chain; prefix = :effect, each = true)
    @test length(rates) == 20
    @test from_inference(effects, chain; each = true) == rates
    @test length(to_parameters(delay, chain; prefix = :delay)) == 4

    # A model with data of its own can be a part too.
    @wren function around(inner)
        g ~ inner
    end
    chain = Wren.nuts(
        Xoshiro(1), around(to_wren(leaf, data)), 10, 1;
        adtype = Wren.AutoForwardDiff(), progress = false
    )
    @test from_inference(leaf, chain; prefix = Symbol("g.θ"), each = true) ==
        from_inference(leaf, chain; each = true)
end

@testitem "the part of a chain to read has to be clear" setup = [Fits] begin
    using DynamicPPL: DynamicPPL, @varname, VarName

    draws = [2.1, 1.8]
    chain = chain_of(
        @varname(first.shape) => draws, @varname(second.shape) => 2 .* draws,
        @varname(other) => draws; key = VarName
    )
    read(; options...) =
        shape.(from_inference(gamma_leaf, chain; each = true, options...))
    @test read(; prefix = :first) == draws
    @test read(; prefix = "second") == 2 .* draws
    @test_throws ["several names: first, second", "`prefix`"] read()
    @test_throws ["GammaLeaf", "`third`", "first.shape", "other"] read(;
        prefix = :third
    )
    @test_throws "does not have every parameter" from_inference(
        two_leaf, chain; each = true
    )
end

@testitem "values that give no law leave a part usable" setup = [Fits] begin
    using DynamicPPL, Wren
    using Wren: @addloglikelihood, @wren

    # Bounds out of order make no law, and the model still reads its mean.
    law = InferenceAdapters.uncertain(
        Uniform, :a => Uniform(4.0, 5.0), :b => Uniform(1.0, 2.0)
    )
    @model function turing_larger(part)
        d ~ to_submodel(part)
        DynamicPPL.@addlogprob! logpdf(Normal(mean(d), 1.0), 0.5)
    end
    model = turing_larger(to_turing(law))
    @test DynamicPPL.logjoint(model, VarInfo(model)) == -Inf
    @wren function wren_larger(part)
        d = u ~ part
        @addloglikelihood logpdf(Normal(mean(d), 1.0), 0.5)
    end
    result = Wren.simulate(wren_larger(to_wren(law)), Wren.FromPrior())
    @test Wren.logjoint(result) == -Inf

    # A model with data returns a law there as well.
    model = to_wren(law, [2.0])
    result = Wren.simulate(model, Wren.FromPrior())
    @test Wren.logjoint(result) == -Inf
    @test Wren.return_value(result) isa Uniform
    model = to_turing(law, [2.0])
    @test DynamicPPL.logjoint(model, VarInfo(model)) == -Inf
    @test model() isa Uniform

    @test_throws "takes none here" to_wren(law; loglik = no_data)
    @test_throws "takes none here" to_turing(law; prefix = :d)
    for verb in (to_wren, to_turing)
        @test_throws ArgumentError verb(fixed_leaf)
    end
end

@testitem "the score of a model is compiled for its own types" setup = [
    Fits,
] begin
    using DynamicPPL, Wren
    using InferenceAdapters: _checked_score_law

    # Compiled for any argument, it is looked up again in every gradient, which
    # costs more than the rest of a small model.
    ours(law, data) = sum(logpdf.(law, data))
    law = InferenceAdapters.uncertain(Gamma(2.0, 1.0))
    in_wren = to_wren(law, data; loglik = ours)
    Wren.logjoint(
        in_wren, Wren.@vnt begin
            θ.alpha := 2.1
            θ.theta := 0.9
        end
    )
    in_turing = to_turing(law, data; loglik = ours)
    DynamicPPL.logjoint(in_turing, DynamicPPL.VarInfo(in_turing))
    compiled = [
        instance.specTypes for method in methods(_checked_score_law)
            for instance in Base.specializations(method)
            if instance !== nothing
    ]
    @test any(types -> typeof(ours) in types.parameters, compiled)
    @test !any(types -> Base.isvatuple(types), compiled)
end

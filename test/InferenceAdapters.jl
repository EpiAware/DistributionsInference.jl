@testitem "every extension loads" begin
    using EpiAwarePackageTools: test_extensions_load

    test_extensions_load(InferenceAdapters; env = @__DIR__)
end

@testitem "the exported and public names are the declared ones" begin
    # `export` carries the names a caller writes. `public` carries the ones a
    # caller implements or that another package owns: ComposedDistributions
    # exports `default_prior` and LogDensityProblems exports `logdensity`, so
    # exporting either here would make it ambiguous.
    all_names = names(InferenceAdapters)
    exported =
        filter(s -> Base.isexported(InferenceAdapters, s), all_names)
    @test sort(exported) == [
        :InferenceAdapters, :parameter_rows,
    ]
    @test sort(setdiff(all_names, exported)) == [
        Symbol("@uncertain"), :Cell, :DefaultPrior, :FitLogDensity, :Known,
        :Level, :ParameterDistribution, :Priors, :Uncertain,
        :UnconstrainedLogDensity,
        :default_loglik, :default_prior, :draw_priors, :estimated_rows,
        :extra_logprior, :extra_prior_state, :flat_priors,
        :from_inference, :is_prior,
        :logdensity, :model_priors, :named_rows, :observations, :param_names,
        :param_supports, :parameter_names, :path_hint, :prior_law,
        :prior_limits, :priors, :rebuild_leaf, :reconstruct_rows,
        :reported_parameters, :template, :to_chain, :to_constrained,
        :to_logdensity, :to_parameter_distribution, :to_parameters, :to_turing,
        :to_unconstrained, :to_wren, :uncertain, :uncertain_specs, :value_paths,
        :with_named_rows,
    ]
end

@testitem "an unknown keyword is named beside the valid ones" setup = [Fits] begin
    using DynamicPPL, Wren
    using EpiAwarePackageTools: test_option_validation

    for (verb, valid) in (
            to_logdensity => [:loglik, :priors, :unconstrained],
            to_turing => [:prefix, :loglik], to_wren => [:loglik],
        )
        test_option_validation(valid; n = 5) do name
            verb(leaf, data; name => 1)
        end
    end
    for verb in (to_parameters, from_inference)
        @test_throws ArgumentError verb(leaf, [2.0 2.1]; bogus = 1)
    end

    # Sampling belongs to Turing and to Wren.
    @test_throws ["ArgumentError", "sample"] to_turing(leaf, data, :nuts, 10)
    @test_throws ["ArgumentError", "Wren.nuts"] to_wren(leaf, data, 10)
end

@testitem "every verb refuses an object that estimates nothing" setup = [
    Fits,
] begin
    using Bijectors, DynamicPPL, Wren

    chains = (
        zeros(0, 3), empty_chain(5), empty_chain(5; key = DynamicPPL.VarName),
    )
    builds = (
        () -> to_logdensity(fixed_leaf, data),
        () -> to_logdensity(fixed_leaf, data; unconstrained = true),
        () -> to_turing(fixed_leaf, data), () -> to_wren(fixed_leaf, data),
    )
    readbacks = Iterators.map(chains) do chain
        return (
            () -> from_inference(fixed_leaf, chain),
            () -> from_inference(fixed_leaf, chain, mean),
            () -> from_inference(fixed_leaf, chain; each = true),
            () -> to_parameters(fixed_leaf, chain),
            () -> to_parameter_distribution(fixed_leaf, chain),
        )
    end
    refusal = ["ArgumentError", "has nothing to fit", "uncertain("]
    for call in Iterators.flatten((builds, Iterators.flatten(readbacks)))
        @test_throws refusal call()
    end
    # So is a chain that has a parameter the object does not.
    chain = chain_of(@varname(d.shape) => [1.0, 2.0]; key = DynamicPPL.VarName)
    @test_throws ArgumentError from_inference(fixed_leaf, chain, mean)
end

@testitem "a verb with no extension loaded names the package to load" setup = [
    Fits,
] begin
    # The other items load the packages, so this needs a new session.
    @test run_alone(
        """
        using InferenceAdapters, Distributions, Test
        using InferenceAdapters: from_inference, to_chain, to_constrained,
            to_logdensity, to_parameter_distribution, to_turing,
            to_unconstrained, to_wren
        rows = [(name = :shape, value = 2.0, prior = LogNormal(0.0, 0.2),
            support = (0.0, Inf))]
        prob = to_logdensity(rows, [1.5, 2.0])
        free = to_logdensity(rows, [1.5]; unconstrained = true)
        for (call, package) in (
                (() -> to_constrained(prob, [0.0]), "Bijectors"),
                (() -> to_unconstrained(prob, [2.0]), "Bijectors"),
                (() -> from_inference(free, [0.0]), "Bijectors"),
                (() -> to_parameter_distribution(rows, [1.5 2.0]), "Bijectors"),
                (() -> to_turing(rows, [1.5]), "DynamicPPL"),
                (() -> to_wren(rows, [1.5]), "Wren"),
                (() -> to_chain(rows, [1.5 2.0]), "FlexiChains"),
            )
            extension = "InferenceAdapters\$(package)Ext"
            @test_throws ["ArgumentError", package, extension] call()
        end
        """
    )
end

@testitem "a law and raw draws need no other package" setup = [Fits] begin
    @test run_alone(
        """
        using InferenceAdapters, Distributions, Test
        using InferenceAdapters: from_inference, logdensity, param_supports,
            to_logdensity, to_parameters, uncertain

        struct Delay{T <: Real} <: ContinuousUnivariateDistribution
            mu::T
            sigma::T
        end
        Distributions.params(d::Delay) = (d.mu, d.sigma)
        Distributions.logpdf(d::Delay, x::Real) =
            logpdf(LogNormal(d.mu, d.sigma), x)
        InferenceAdapters.param_supports(::Delay) =
            ((-Inf, Inf), (0.0, Inf))

        y = [1.5, 2.0, 3.2]
        for law in (Delay, LogNormal)
            prob = to_logdensity(
                uncertain(law(0.0, 1.0)), y; priors = false)
            @test logdensity(prob, [0.5, 0.8]) ≈
                sum(logpdf.(LogNormal(0.5, 0.8), y))
            draws = [0.4 0.6; 0.7 0.9]
            @test to_parameters(prob, draws) ==
                (mu = [0.4, 0.6], sigma = [0.7, 0.9])
            @test from_inference(prob, draws, mean) == law(0.5, 0.8)
        end
        loaded = [package.name for package in keys(Base.loaded_modules)]
        for name in ("ComposedDistributions", "FlexiChains")
            @test !(name in loaded)
        end
        """
    )
end

@testitem "a chain from Wren is read with nothing else loaded" setup = [
    Fits,
] begin
    @test run_alone(
        """
        using InferenceAdapters, Distributions, ForwardDiff, Random, Test
        using Wren
        using InferenceAdapters: from_inference, to_wren, uncertain
        delay = uncertain(Gamma(2.0, 1.5))
        model = to_wren(delay, [1.5, 2.0, 3.2])
        chain = Wren.nuts(
            Xoshiro(1), model, 20, 1; adtype = Wren.AutoForwardDiff(),
            progress = false
        )
        @test from_inference(delay, chain, mean) isa Gamma
        """
    )
end

@testitem "to_turing needs DynamicPPL alone" setup = [Fits] begin
    # The readback uses FlexiChains, which the user need not load.
    @test run_alone(
        """
        using InferenceAdapters, Distributions, DynamicPPL, Test
        delay = InferenceAdapters.uncertain(Gamma(2.0, 1.5))
        model = InferenceAdapters.to_turing(delay, [1.5, 2.0, 3.2])
        @test isfinite(DynamicPPL.logjoint(model, DynamicPPL.VarInfo(model)))
        """
    )
end

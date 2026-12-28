@testitem "every extension loads" begin
    using EpiAwarePackageTools: test_extensions_load

    test_extensions_load(DistributionsInference; env = @__DIR__)
end

@testitem "the exported and public names are the declared ones" begin
    # `export` carries the names a caller writes. `public` carries the ones a
    # caller implements or that another package owns: ComposedDistributions
    # exports `default_prior` and LogDensityProblems exports `logdensity`, so
    # exporting either here would make it ambiguous.
    all_names = names(DistributionsInference)
    exported =
        filter(s -> Base.isexported(DistributionsInference, s), all_names)
    @test sort(exported) == [
        :DistributionsInference, :parameter_rows, :with_priors,
    ]
    @test sort(setdiff(all_names, exported)) == [
        :FitLogDensity, :UnconstrainedLogDensity, :WithPriors,
        :default_loglik, :default_prior, :estimated_rows,
        :extra_logprior, :extra_prior_state, :flat_priors,
        :from_inference, :logdensity, :model_priors, :observations,
        :reconstruct_rows, :template, :to_chain, :to_constrained,
        :to_logdensity, :to_parameter_distribution, :to_parameters,
        :to_turing, :to_unconstrained, :to_wren,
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
    refusal = ["ArgumentError", "estimates nothing", "parameter_rows"]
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
        using DistributionsInference, Distributions, Test
        using DistributionsInference: from_inference, to_constrained,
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
            )
            extension = "DistributionsInference\$(package)Ext"
            @test_throws ["ArgumentError", package, extension] call()
        end
        """
    )
end

@testitem "to_turing needs DynamicPPL alone" setup = [Fits] begin
    # The readback uses FlexiChains, which the user need not load.
    @test run_alone(
        """
        using DistributionsInference, Distributions, DynamicPPL, Test
        model = DistributionsInference.to_turing(
            Gamma(2.0, 1.5), [1.5, 2.0, 3.2])
        @test isfinite(DynamicPPL.logjoint(model, DynamicPPL.VarInfo(model)))
        """
    )
end

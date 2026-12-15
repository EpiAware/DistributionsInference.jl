@testitem "Package loads" begin
    using DistributionsInference

    @test isdefined(DistributionsInference, :DistributionsInference)
end

@testitem "the exported and public surfaces are the declared ones" begin
    using DistributionsInference

    # `export` carries the names a caller writes; `public` carries the ones a
    # caller implements or that a package loaded alongside this one owns.
    # Pinning both catches a name that drifts across the line. Two names are
    # load-bearing on the `public` side: `ComposedDistributions` exports
    # `default_prior` and `LogDensityProblems` exports `logdensity`, so
    # exporting either here makes it ambiguous in a session holding both.
    exported = sort(
        filter(
            s -> Base.isexported(DistributionsInference, s),
            names(DistributionsInference)
        )
    )
    public_only = sort(setdiff(names(DistributionsInference), exported))

    @test exported == [
        :DistributionsInference,
        :NegBin,
        :dist_to_logdensity,
        :dist_to_turing,
        :dist_to_wren,
        :distribution_to_logdensity,
        :distribution_to_turing,
        :distribution_to_wren,
        :inference_to_dist,
        :inference_to_distribution,
        :inference_to_parameter_distribution,
        :inference_to_parameters,
        :logdensity_to_objective,
        :objective_to_distribution,
        :parameter_rows,
        :with_priors,
    ]
    @test public_only == [
        :FitLogDensity,
        :UnconstrainedLogDensity,
        :WithPriors,
        :default_prior,
        :draws_to_chain,
        :estimated_rows,
        :extra_logprior,
        :extra_prior_state,
        :flat_dimension,
        :flat_priors,
        :logdensity,
        :observations,
        :reconstruct,
        :template,
        :to_constrained,
        :to_unconstrained,
    ]
end

@testitem "the removed verbs no longer exist" begin
    using DistributionsInference

    for name in (
            :optimise_distribution, :minimise, :distribution_to_objective,
            :distribution_to_advancedmh, :inference_to_distributions,
            :inference_to_dists,
        )
        @test !isdefined(DistributionsInference, name)
    end
end

@testitem "each short alias is the same binding as its full name" begin
    using DistributionsInference

    @test dist_to_logdensity === distribution_to_logdensity
    @test dist_to_turing === distribution_to_turing
    @test dist_to_wren === distribution_to_wren
    @test inference_to_dist === inference_to_distribution
end

@testitem "an unknown keyword names the keyword and the valid set" begin
    using DistributionsInference, Distributions

    rows = [
        (
            name = :shape, value = 2.0, prior = LogNormal(0.0, 0.2),
            support = (0.0, Inf),
        ),
    ]
    err = try
        distribution_to_logdensity(rows, [1.5]; logglik = sum)
        nothing
    catch e
        e
    end
    @test err isa ArgumentError
    @test occursin("logglik", err.msg)
    @test occursin("loglik", err.msg)
    @test occursin("unconstrained", err.msg)

    # The alias validates identically.
    @test_throws ArgumentError dist_to_logdensity(rows, [1.5]; bogus = 1)
    @test_throws ArgumentError inference_to_parameters(
        rows, [2.0 2.1]; bogus = 1
    )
    @test_throws ArgumentError inference_to_distribution(
        rows, [2.0 2.1]; bogus = 1
    )
end

@testitem "a verb refuses an object that estimates nothing" begin
    using DistributionsInference, Distributions

    fixed = [
        (name = :shape, value = 2.0, prior = nothing, support = (0.0, Inf)),
    ]
    for call in (
            () -> distribution_to_logdensity(fixed, [1.5]),
            () -> distribution_to_logdensity(
                fixed, [1.5]; unconstrained = true
            ),
            () -> inference_to_parameters(fixed, zeros(0, 3)),
            () -> inference_to_distribution(fixed, zeros(0, 3)),
            () -> inference_to_distribution(fixed, zeros(0, 3); each = true),
        )
        err = try
            call()
            nothing
        catch e
            e
        end
        @test err isa ArgumentError
        @test occursin("estimates nothing", err.msg)
    end
end

@testitem "an extension-backed stub names the package to load" begin
    using DistributionsInference

    # Without its trigger package each stub raises an `ArgumentError` naming
    # the package and the extension, rather than a `MethodError` that names
    # neither. Sibling items load `Bijectors` and `DynamicPPL`, so this is
    # only reachable in a fresh process. The `FlexiChains` readback stubs
    # have the same coverage in `test/readback.jl`.
    script = """
    using DistributionsInference, Distributions

    rows = [(name = :shape, value = 2.0, prior = LogNormal(0.0, 0.2),
        support = (0.0, Inf))]
    prob = DistributionsInference.distribution_to_logdensity(rows, [1.5, 2.0])

    cases = [
        (() -> DistributionsInference.logdensity_to_objective(prob),
            "Bijectors", "DistributionsInferenceBijectorsExt"),
        (() -> DistributionsInference.to_constrained(prob, [0.0]),
            "Bijectors", "DistributionsInferenceBijectorsExt"),
        (() -> DistributionsInference.to_unconstrained(prob, [2.0]),
            "Bijectors", "DistributionsInferenceBijectorsExt"),
        (() -> DistributionsInference.objective_to_distribution(prob, [0.0]),
            "Bijectors", "DistributionsInferenceBijectorsExt"),
        (() -> DistributionsInference.inference_to_parameter_distribution(
                rows, [1.5 2.0]),
            "Bijectors", "DistributionsInferenceBijectorsExt"),
        (() -> DistributionsInference.distribution_to_turing(rows, [1.5]),
            "DynamicPPL", "DistributionsInferenceDynamicPPLExt"),
        (() -> DistributionsInference.distribution_to_wren(rows, [1.5]),
            "Wren", "DistributionsInferenceWrenExt"),
    ]
    for (call, pkg, ext) in cases
        thrown = try
            call()
            nothing
        catch e
            e
        end
        thrown isa ArgumentError ||
            error("expected an ArgumentError, got \$(repr(thrown))")
        occursin(pkg, thrown.msg) ||
            error("the message does not name \$pkg: \$(thrown.msg)")
        occursin(ext, thrown.msg) ||
            error("the message does not name \$ext: \$(thrown.msg)")
    end
    print("stub-error-ok")
    """

    out = IOBuffer()
    cmd = `$(Base.julia_cmd()) --project=$(Base.active_project())
           --startup-file=no -e $script`
    ok = success(pipeline(cmd; stdout = out, stderr = out))
    output = String(take!(out))
    ok || println(output)
    @test ok
    @test occursin("stub-error-ok", output)
end

# Native fit-protocol support (`parameter_rows` and splat `reconstruct`) for
# standard parametric `Distributions.jl` univariate families. Every row on a
# bare distribution is fixed (`prior = nothing`, `flat_dimension == 0`),
# matching `ModifiedDistributionsExt`, while wrapper subtypes (`Truncated`,
# `MixtureModel`, ...) stay excluded so flattened wrapper parameters are never
# misreported.

@testitem "bare distributions: parameter_rows reports names, values, fixed priors and parameter supports" begin
    using DistributionsInference, Distributions

    cases = [
        (Normal(1.0, 2.0), [(:mu, 1.0, (-Inf, Inf)), (:sigma, 2.0, (0.0, Inf))]),
        (LogNormal(0.5, 0.3), [(:mu, 0.5, (-Inf, Inf)), (:sigma, 0.3, (0.0, Inf))]),
        (Gamma(2.0, 1.5), [(:shape, 2.0, (0.0, Inf)), (:scale, 1.5, (0.0, Inf))]),
        (Weibull(1.8, 3.0), [(:shape, 1.8, (0.0, Inf)), (:scale, 3.0, (0.0, Inf))]),
        (Exponential(2.5), [(:scale, 2.5, (0.0, Inf))]),
        (Uniform(-1.0, 4.0), [(:lower, -1.0, (-Inf, Inf)), (:upper, 4.0, (-Inf, Inf))]),
        (Beta(2.0, 5.0), [(:alpha, 2.0, (0.0, Inf)), (:beta, 5.0, (0.0, Inf))]),
        (InverseGamma(3.0, 2.0), [(:shape, 3.0, (0.0, Inf)), (:scale, 2.0, (0.0, Inf))]),
        (Cauchy(0.5, 1.2), [(:mu, 0.5, (-Inf, Inf)), (:scale, 1.2, (0.0, Inf))]),
        (Laplace(-0.2, 0.8), [(:mu, -0.2, (-Inf, Inf)), (:scale, 0.8, (0.0, Inf))]),
        (Logistic(1.0, 0.5), [(:mu, 1.0, (-Inf, Inf)), (:scale, 0.5, (0.0, Inf))]),
        (Pareto(2.0, 1.0), [(:shape, 2.0, (0.0, Inf)), (:scale, 1.0, (0.0, Inf))]),
        (Poisson(4.2), [(:lambda, 4.2, (0.0, Inf))]),
        (Bernoulli(0.3), [(:p, 0.3, (0.0, 1.0))]),
        (Geometric(0.25), [(:p, 0.25, (0.0, 1.0))]),
        (NegativeBinomial(3.0, 0.4), [(:r, 3.0, (0.0, Inf)), (:p, 0.4, (0.0, 1.0))]),
    ]

    for (d, expected) in cases
        rows = parameter_rows(d)
        @test length(rows) == length(expected)
        for (row, (name, val, sup)) in zip(rows, expected)
            @test row.name == name
            @test row.value == val
            @test row.prior === nothing
            @test row.support == sup
        end
        @test DistributionsInference.flat_dimension(d) == 0
        @test isempty(DistributionsInference.estimated_rows(d))
        @test DistributionsInference.reconstruct(d, Float64[]) === d
        @test_throws DimensionMismatch DistributionsInference.reconstruct(d, [1.0])
    end
end

@testitem "bare distributions: wrapper subtypes are not matched by the closed family union" begin
    using DistributionsInference, Distributions

    wrappers = (
        truncated(Gamma(2.0, 1.0); lower = 0.0, upper = 10.0),
        MixtureModel([Normal(0.0, 1.0), Normal(2.0, 1.0)]),
    )
    for w in wrappers
        @test_throws ArgumentError parameter_rows(w)
        @test_throws ArgumentError DistributionsInference.reconstruct(w, Float64[])
    end
end

@testitem "bare distributions: with_priors attaches parameter-domain priors and preserves row-vector return type" begin
    using DistributionsInference, Distributions

    # LogNormal's :mu lives on (-Inf, Inf) even though the distribution's data
    # support is (0, Inf); parameter-domain supports keep default_prior honest.
    ln_rows = with_priors(LogNormal(0.5, 0.3))
    @test ln_rows isa Vector{<:NamedTuple}
    @test ln_rows[1].name == :mu && ln_rows[1].prior isa Normal
    @test ln_rows[2].name == :sigma && ln_rows[2].prior isa Truncated
    @test DistributionsInference.flat_dimension(ln_rows) == 2

    nb_rows = with_priors(NegativeBinomial(3.0, 0.4))
    @test nb_rows[1].name == :r && nb_rows[1].prior isa Truncated
    @test nb_rows[2].name == :p && nb_rows[2].prior == Uniform(0, 1)
end

@testitem "bare distributions: overriding parameter_rows alone enables automatic splat reconstruct" begin
    using DistributionsInference

    # Run in a fresh subprocess so overriding `parameter_rows(::Gamma)` and
    # `parameter_rows(::Exponential)` cannot affect sibling test items.
    script = """
    using DistributionsInference, Distributions, Bijectors, Optim, ADTypes, ForwardDiff

    function DistributionsInference.parameter_rows(d::Gamma)
        return [
            (name = :shape, value = shape(d),
                prior = LogNormal(log(2.0), 0.5), support = (0.0, Inf)),
            (name = :scale, value = scale(d), prior = nothing,
                support = (0.0, Inf))]
    end

    function DistributionsInference.parameter_rows(d::Exponential)
        return [(name = :scale, value = scale(d),
            prior = LogNormal(0.0, 0.5), support = (0.0, Inf))]
    end

    # Partial estimation (shape estimated, scale fixed): no custom reconstruct written.
    g = Gamma(2.0, 1.5)
    g_rebuilt = DistributionsInference.reconstruct(g, [3.25])
    g_rebuilt == Gamma(3.25, 1.5) || error("unexpected Gamma rebuild: \$g_rebuilt")

    # ForwardDiff Dual flows cleanly through splat reconstruction.
    prob = distribution_to_logdensity(g, [1.5, 2.0, 3.2, 2.8])
    grad = ForwardDiff.gradient(x -> DistributionsInference.logdensity(prob, x), [2.5])
    all(isfinite, grad) || error("non-finite gradient: \$grad")

    fitted = optimise_distribution(g, [1.5, 2.0, 3.2, 2.8], LBFGS();
        autodiff = AutoForwardDiff())
    fitted isa Gamma || error("expected Gamma, got \$(typeof(fitted))")
    fitted.θ == 1.5 || error("fixed scale drifted: \$(fitted.θ)")

    # 1-parameter family splat reconstruct.
    e = Exponential(1.0)
    e_rebuilt = DistributionsInference.reconstruct(e, [2.75])
    e_rebuilt == Exponential(2.75) || error("unexpected Exponential rebuild: \$e_rebuilt")

    print("splat-reconstruct-ok")
    """

    out = IOBuffer()
    cmd = `$(Base.julia_cmd()) --project=$(Base.active_project())
           --startup-file=no -e $script`
    ok = success(pipeline(cmd; stdout = out, stderr = out))
    output = String(take!(out))
    ok || println(output)
    @test ok
    @test occursin("splat-reconstruct-ok", output)
end

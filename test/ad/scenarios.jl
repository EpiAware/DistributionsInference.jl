# PACKAGE-OWNED — scaffold writes this once and never overwrites it.
#
# Per-backend AD gradient test items. Each backend is its own `@testitem`,
# tagged so the per-backend CI can select it with a tag filter (e.g.
# `julia test/ad/runtests.jl enzyme_reverse`). The harness wiring lives in the
# managed `setup.jl`; the scenarios come from `ADFixtures`. Each item calls
# the kit's `test_working_backend` directly rather than the thin local in
# `setup.jl`, which forwards only `category`: these scenarios need a tighter
# tolerance than the harness default (see `tolerances.jl`).

@testitem "ForwardDiff gradients (marginal)" tags = [
    :ad, :forwarddiff,
] setup = [
    ADHelpers, ADTolerances,
] begin
    EpiAwarePackageTools.test_working_backend(
        REG, "ForwardDiff"; rtol = AD_RTOL, atol = AD_ATOL,
        scenario_kwargs = (; category = :marginal)
    )
end

@testitem "ReverseDiff (tape) gradients (marginal)" tags = [
    :ad, :reversediff,
] setup = [
    ADHelpers, ADTolerances,
] begin
    EpiAwarePackageTools.test_working_backend(
        REG, "ReverseDiff (tape)"; rtol = AD_RTOL, atol = AD_ATOL,
        scenario_kwargs = (; category = :marginal)
    )
end

@testitem "ReverseDiff (compiled) gradients (marginal)" tags = [
    :ad, :reversediff_compiled,
] setup = [
    ADHelpers, ADTolerances,
] begin
    EpiAwarePackageTools.test_working_backend(
        REG, "ReverseDiff (compiled)"; rtol = AD_RTOL, atol = AD_ATOL,
        scenario_kwargs = (; category = :marginal)
    )
end

@testitem "Enzyme forward gradients (marginal)" tags = [
    :ad, :enzyme, :enzyme_forward,
] setup = [
    ADHelpers, ADTolerances,
] begin
    EpiAwarePackageTools.test_working_backend(
        REG, "Enzyme forward"; rtol = AD_RTOL, atol = AD_ATOL,
        scenario_kwargs = (; category = :marginal)
    )
end

@testitem "Enzyme reverse gradients (marginal)" tags = [
    :ad, :enzyme, :enzyme_reverse,
] setup = [
    ADHelpers, ADTolerances,
] begin
    EpiAwarePackageTools.test_working_backend(
        REG, "Enzyme reverse"; rtol = AD_RTOL, atol = AD_ATOL,
        scenario_kwargs = (; category = :marginal)
    )
end

@testitem "Mooncake reverse gradients (marginal)" tags = [
    :ad, :mooncake, :mooncake_reverse,
] setup = [
    ADHelpers, ADTolerances,
] begin
    EpiAwarePackageTools.test_working_backend(
        REG, "Mooncake reverse"; rtol = AD_RTOL, atol = AD_ATOL,
        scenario_kwargs = (; category = :marginal)
    )
end

@testitem "Mooncake forward gradients (marginal)" tags = [
    :ad, :mooncake, :mooncake_forward,
] setup = [
    ADHelpers, ADTolerances,
] begin
    EpiAwarePackageTools.test_working_backend(
        REG, "Mooncake forward"; rtol = AD_RTOL, atol = AD_ATOL,
        scenario_kwargs = (; category = :marginal)
    )
end

# Numerically integrated convolutions, with the looser tolerance their
# quadrature noise needs (see `_quadrature_scenarios` in ADFixtures).

@testitem "ForwardDiff gradients (quadrature)" tags = [
    :ad, :forwarddiff,
] setup = [
    ADHelpers, ADTolerances,
] begin
    EpiAwarePackageTools.test_working_backend(
        REG, "ForwardDiff";
        rtol = AD_QUADRATURE_RTOL, atol = AD_QUADRATURE_ATOL,
        scenario_kwargs = (; category = :quadrature)
    )
end

@testitem "ReverseDiff (tape) gradients (quadrature)" tags = [
    :ad, :reversediff,
] setup = [
    ADHelpers, ADTolerances,
] begin
    EpiAwarePackageTools.test_working_backend(
        REG, "ReverseDiff (tape)";
        rtol = AD_QUADRATURE_RTOL, atol = AD_QUADRATURE_ATOL,
        scenario_kwargs = (; category = :quadrature)
    )
end

@testitem "ReverseDiff (compiled) gradients (quadrature)" tags = [
    :ad, :reversediff_compiled,
] setup = [
    ADHelpers, ADTolerances,
] begin
    EpiAwarePackageTools.test_working_backend(
        REG, "ReverseDiff (compiled)";
        rtol = AD_QUADRATURE_RTOL, atol = AD_QUADRATURE_ATOL,
        scenario_kwargs = (; category = :quadrature)
    )
end

@testitem "Enzyme forward gradients (quadrature)" tags = [
    :ad, :enzyme, :enzyme_forward,
] setup = [
    ADHelpers, ADTolerances,
] begin
    EpiAwarePackageTools.test_working_backend(
        REG, "Enzyme forward";
        rtol = AD_QUADRATURE_RTOL, atol = AD_QUADRATURE_ATOL,
        scenario_kwargs = (; category = :quadrature)
    )
end

@testitem "Enzyme reverse gradients (quadrature)" tags = [
    :ad, :enzyme, :enzyme_reverse,
] setup = [
    ADHelpers, ADTolerances,
] begin
    EpiAwarePackageTools.test_working_backend(
        REG, "Enzyme reverse";
        rtol = AD_QUADRATURE_RTOL, atol = AD_QUADRATURE_ATOL,
        scenario_kwargs = (; category = :quadrature)
    )
end

@testitem "Mooncake reverse gradients (quadrature)" tags = [
    :ad, :mooncake, :mooncake_reverse,
] setup = [
    ADHelpers, ADTolerances,
] begin
    EpiAwarePackageTools.test_working_backend(
        REG, "Mooncake reverse";
        rtol = AD_QUADRATURE_RTOL, atol = AD_QUADRATURE_ATOL,
        scenario_kwargs = (; category = :quadrature)
    )
end

@testitem "Mooncake forward gradients (quadrature)" tags = [
    :ad, :mooncake, :mooncake_forward,
] setup = [
    ADHelpers, ADTolerances,
] begin
    EpiAwarePackageTools.test_working_backend(
        REG, "Mooncake forward";
        rtol = AD_QUADRATURE_RTOL, atol = AD_QUADRATURE_ATOL,
        scenario_kwargs = (; category = :quadrature)
    )
end

# The DynamicPPL turing model, kept apart because DynamicPPL needs runtime
# activity under Enzyme (see `_dynamicppl_scenarios` in ADFixtures). The
# Enzyme entries here are the runtime-activity ones; the strict entries run
# every other scenario.

@testitem "ForwardDiff gradients (dynamicppl)" tags = [
    :ad, :forwarddiff,
] setup = [
    ADHelpers, ADTolerances,
] begin
    EpiAwarePackageTools.test_working_backend(
        REG, "ForwardDiff"; rtol = AD_RTOL, atol = AD_ATOL,
        scenario_kwargs = (; category = :dynamicppl)
    )
end

@testitem "ReverseDiff (tape) gradients (dynamicppl)" tags = [
    :ad, :reversediff,
] setup = [
    ADHelpers, ADTolerances,
] begin
    EpiAwarePackageTools.test_working_backend(
        REG, "ReverseDiff (tape)"; rtol = AD_RTOL, atol = AD_ATOL,
        scenario_kwargs = (; category = :dynamicppl)
    )
end

@testitem "ReverseDiff (compiled) gradients (dynamicppl)" tags = [
    :ad, :reversediff_compiled,
] setup = [
    ADHelpers, ADTolerances,
] begin
    EpiAwarePackageTools.test_working_backend(
        REG, "ReverseDiff (compiled)"; rtol = AD_RTOL, atol = AD_ATOL,
        scenario_kwargs = (; category = :dynamicppl)
    )
end

@testitem "Enzyme forward (runtime activity) gradients (dynamicppl)" tags = [
    :ad, :enzyme, :enzyme_forward,
] setup = [
    ADHelpers, ADTolerances,
] begin
    EpiAwarePackageTools.test_working_backend(
        REG, "Enzyme forward (runtime activity)";
        rtol = AD_RTOL, atol = AD_ATOL,
        scenario_kwargs = (; category = :dynamicppl)
    )
end

@testitem "Enzyme reverse (runtime activity) gradients (dynamicppl)" tags = [
    :ad, :enzyme, :enzyme_reverse,
] setup = [
    ADHelpers, ADTolerances,
] begin
    EpiAwarePackageTools.test_working_backend(
        REG, "Enzyme reverse (runtime activity)";
        rtol = AD_RTOL, atol = AD_ATOL,
        scenario_kwargs = (; category = :dynamicppl)
    )
end

@testitem "Mooncake reverse gradients (dynamicppl)" tags = [
    :ad, :mooncake, :mooncake_reverse,
] setup = [
    ADHelpers, ADTolerances,
] begin
    EpiAwarePackageTools.test_working_backend(
        REG, "Mooncake reverse"; rtol = AD_RTOL, atol = AD_ATOL,
        scenario_kwargs = (; category = :dynamicppl)
    )
end

@testitem "Mooncake forward gradients (dynamicppl)" tags = [
    :ad, :mooncake, :mooncake_forward,
] setup = [
    ADHelpers, ADTolerances,
] begin
    EpiAwarePackageTools.test_working_backend(
        REG, "Mooncake forward"; rtol = AD_RTOL, atol = AD_ATOL,
        scenario_kwargs = (; category = :dynamicppl)
    )
end

# A compiled tape is recorded at one point and used at others. A parameter's
# range is checked again at each, whichever side the tape was recorded on.
@testitem "ReverseDiff (compiled) checks ranges on replay" tags = [
    :ad, :reversediff_compiled,
] setup = [ADHelpers] begin
    using Bijectors, DistributionsInference
    using DistributionsInference: logdensity, to_logdensity
    using DistributionsInference.Distributions: Gamma, Normal, Poisson, Uniform
    using ComposedDistributions: compose, uncertain

    function replays_match(prob, points)
        score(x) = logdensity(prob, x)
        return all(Iterators.product(points, points)) do (recorded, x)
            tape = ReverseDiff.compile(
                ReverseDiff.GradientTape(score, recorded)
            )
            result = ReverseDiff.DiffResults.GradientResult(x)
            ReverseDiff.gradient!(result, tape, x)
            value = ReverseDiff.DiffResults.value(result)
            isequal(value, score(x)) || value ≈ score(x) || return false
            gradient = ReverseDiff.DiffResults.gradient(result)
            value == -Inf && return iszero(gradient)
            # The rate of a `Poisson` has no gradient at zero.
            fresh = ReverseDiff.gradient(score, x)
            return any(isnan, fresh) || gradient ≈ fresh
        end
    end

    priors = Dict(:alpha => Normal(2, 2))
    gamma = with_priors(Gamma(2.0, 2.0); priors)
    data = [0.2, 0.4]
    # Inside, outside, and on the end, where the law does not exist.
    points = [[2.0, 1.0], [-1.5, 2.0], [1.0, 0.0], [0.7, 3.0]]
    @test replays_match(to_logdensity(gamma, data), points)
    # A `Poisson` exists on the end.
    @test replays_match(
        to_logdensity(Poisson(1.0), [0, 0]), [[0.0], [1.2], [-1.0]]
    )
    # Far out, an unconstrained value rounds to the end of its range.
    @test replays_match(
        to_logdensity(gamma, data; unconstrained = true),
        [[0.7, 0.2], [0.1, -800.0], [0.1, 800.0]]
    )
    # The bounds of a `Uniform` move past the data, and cross.
    bounds = [[0.0, 5.0], [1.0, 5.0], [5.0, 0.0]]
    @test replays_match(to_logdensity(Uniform(0.0, 5.0), [0.3, 2.0]), bounds)
    uniform = uncertain(
        Uniform(0.0, 5.0); a = Normal(0.0, 2.0), b = Normal(5.0, 2.0)
    )
    tree = compose((x = uniform, y = Gamma(2.0, 1.0)))
    @test replays_match(to_logdensity(tree, [[0.3, 1.0], [2.0, 1.0]]), bounds)
end

@testitem "ForwardDiff scores a value on the end of its range" tags = [
    :ad, :forwarddiff,
] setup = [ADHelpers] begin
    using DistributionsInference
    using DistributionsInference: logdensity, to_logdensity
    using DistributionsInference.Distributions: Gamma, Poisson

    score(prob, x) = ForwardDiff.value(
        logdensity(prob, [ForwardDiff.Dual(v, 1.0) for v in x])
    )
    gamma = to_logdensity(Gamma(2.0, 2.0), [0.2, 0.4])
    @test score(gamma, [1.0, 0.0]) == -Inf
    counts = to_logdensity(Poisson(1.0), [0, 0])
    @test score(counts, [0.0]) ≈ logdensity(counts, [0.0])
end

@testitem "ReverseDiff (compiled) refuses a tape that has gone stale" tags = [
    :ad, :reversediff_compiled,
] setup = [ADHelpers] begin
    using DistributionsInference
    using DistributionsInference: logdensity, to_logdensity
    using DistributionsInference.Distributions: Gamma, logpdf

    # A likelihood of the user's own that takes a different branch.
    function loglik(d, data)
        return d.α > 3 ? logpdf(d, data[1]) : logpdf(d, data[2])
    end
    prob = to_logdensity(Gamma(2.0, 1.0), [0.5, 4.0]; loglik)
    tape = ReverseDiff.compile(
        ReverseDiff.GradientTape(x -> logdensity(prob, x), [2.0, 1.0])
    )
    gradient = zeros(2)
    ReverseDiff.gradient!(gradient, tape, [2.5, 1.0])
    @test gradient ≈
        ReverseDiff.gradient(x -> logdensity(prob, x), [2.5, 1.0])
    @test_throws "compiled ReverseDiff tape" ReverseDiff.gradient!(
        gradient, tape, [4.0, 1.0]
    )
end

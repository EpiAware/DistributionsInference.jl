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

# Add latent (or other) scenario groups as the package needs, e.g.:
# @testitem "ForwardDiff gradients (latent)" tags=[:ad, :forwarddiff] setup=[
#     ADHelpers, ADTolerances] begin
#     EpiAwarePackageTools.test_working_backend(
#         REG, "ForwardDiff"; rtol = AD_RTOL, atol = AD_ATOL,
#         scenario_kwargs = (; category = :latent))
# end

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

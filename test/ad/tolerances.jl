# PACKAGE-OWNED — the AD matrix's comparison tolerance.
#
# The shared harness defaults to `rtol = 5e-2`, for gradients that carry the
# noise of a sampler or a quadrature. Most scenarios here are smooth functions
# of a few parameters, where a correct backend agrees with ForwardDiff to near
# machine precision, so the tolerance is tight enough to show a rule that is
# wrong only in a low-order term.
#
# `atol` is tightened too: `isapprox` compares gradient vectors by norm, so a
# small coordinate can be wrong by more than `rtol` of its own value.
#
# Tighten or loosen per backend rather than globally if one ever needs slack,
# and record which backend and why.
@testsnippet ADTolerances begin
    const AD_RTOL = 1.0e-8
    const AD_ATOL = 1.0e-10
    # Numerically integrated convolutions: quadrature noise of about 1e-7
    # relative separates a backend from the ForwardDiff reference.
    const AD_QUADRATURE_RTOL = 1.0e-6
    const AD_QUADRATURE_ATOL = 1.0e-8
end

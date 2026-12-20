# Why `reconstruct_rows` is its own function and not a method of
# `ComposedDistributions.reconstruct`: for the Convolved, Lowered and Modified
# types the flat layout comes from this package's `parameter_rows`, and
# ComposedDistributions has no layout of its own for them to share.

@testitem "ComposedDistributions has no flat layout for these types" begin
    using DistributionsInference, ComposedDistributions, Distributions
    using ConvolvedDistributions: convolved
    using ModifiedDistributions: affine
    import LoweredDistributions as LD

    cases = (
        "Lowered" => LD.lower(Gamma(3.0, 2.0)),
        "Modified" => affine(Gamma(2.0, 1.0); scale = 2.0, shift = 1.0),
        "Convolved" => convolved(Gamma(2.0, 1.5), LogNormal(0.5, 0.4)),
    )
    for (label, leaf) in cases
        @testset "$label" begin
            # A standalone object has no layout in ComposedDistributions.
            @test_throws MethodError ComposedDistributions.flat_dimension(leaf)
            @test_throws MethodError ComposedDistributions.reconstruct(
                leaf, [1.0]
            )
            # This package does, and the round trip holds.
            n = DistributionsInference.flat_dimension(leaf)
            @test n > 0
            rows = DistributionsInference.estimated_rows(leaf)
            values = [row.value for row in rows]
            @test length(values) == n
            rebuilt = DistributionsInference.reconstruct_rows(leaf, values)
            @test rebuilt == leaf
            # Inside a tree the estimated count is zero for
            # ComposedDistributions, which only estimates `uncertain` leaves.
            tree = compose((x = leaf,))
            @test ComposedDistributions.flat_dimension(tree) == 0
        end
    end
end

@testitem "the standalone and in-tree row names differ" begin
    using DistributionsInference, ComposedDistributions, Distributions
    using ModifiedDistributions: affine
    using ConvolvedDistributions: convolved

    modified = affine(Gamma(2.0, 1.0); scale = 2.0, shift = 1.0)
    rows = DistributionsInference.parameter_rows(modified)
    standalone = [row.name for row in rows]
    in_tree = [
        row.name
            for row in DistributionsInference.parameter_rows(
                compose((x = modified,))
            )
    ]
    @test standalone == [:alpha, :theta]
    @test in_tree != standalone

    pair = convolved(Gamma(2.0, 1.5), LogNormal(0.5, 0.4))
    rows = DistributionsInference.parameter_rows(pair)
    standalone = [row.name for row in rows]
    in_tree = [
        row.name
            for row in DistributionsInference.parameter_rows(
                compose((x = pair,))
            )
    ]
    @test in_tree != standalone
end

# Why `reconstruct_rows` is its own function and not a method of
# `ComposedDistributions.reconstruct`: for a modifier, a convolution and a
# `PhaseType` the flat layout comes from `parameter_rows`, and
# ComposedDistributions has no matching layout to share.

@testitem "ComposedDistributions has another layout, or none, for these laws" setup =
    [Fits, Trees] begin
    using ComposedDistributions: flat_dimension, reconstruct
    using ConvolvedDistributions: convolved
    using LoweredDistributions: LoweredDistributions as LD
    using ModifiedDistributions: affine

    for d in (
            affine(Gamma(2.0, 1.0); scale = 2.0, shift = 1.0),
            convolved(Gamma(2.0, 1.5), LogNormal(0.5, 0.4)),
        )
        @test_throws MethodError flat_dimension(d)
        @test_throws MethodError reconstruct(d, [1.0])
        @test reconstruct_rows(d, values_of(estimated_rows(d))) == d
        # In a tree only `uncertain` leaves are estimated, under other names.
        tree = compose((x = d,))
        @test flat_dimension(tree) == 0
        @test names_of(parameter_rows(tree)) != names_of(parameter_rows(d))
    end

    # A law of rates has the same layout in both.
    for d in (LD.lower(Gamma(3.0, 2.0)), LD.Coxian([1.0, 2.0], [0.4, 0.0]))
        x = values_of(estimated_rows(d))
        @test flat_dimension(d) == length(x)
        @test reconstruct(d, x) == reconstruct_rows(d, x)
    end
    # A `PhaseType` is fitted through its rates here.
    pt = LD.PhaseType([1.0, 0.0], [-2.0 2.0; 0.0 -2.0])
    @test _flat_length(pt) != flat_dimension(pt)
end

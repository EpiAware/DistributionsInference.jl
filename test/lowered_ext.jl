# The fit protocol of the lowered laws of LoweredDistributions: rates, and the
# starting weights and exits of a `PhaseType`.

@testsnippet Lowered begin
    using LoweredDistributions: LoweredDistributions as LD, ctmc, lower

    # Starts in phase 1 and leaves from phase 2.
    two_phase = LD.PhaseType([1.0, 0.0], [-2.0 2.0; 0.0 -2.0])
    # Three phases, two possible starts, a skipped transition and three exits.
    three_phase = LD.PhaseType(
        [0.4, 0.6, 0.0], [-3.0 1.0 1.0; 0.0 -2.0 0.5; 0.0 0.0 -1.0]
    )
end

@testitem "a law of rates has a row for each rate" setup = [
    Fits, Lowered,
] begin
    chain = ctmc(:well => (:ill => 0.2), :ill => (:well => 0.3, :dead => 0.1))
    for (obj, names, values) in (
            (lower(Gamma(3.0, 2.0)), [:rate_delay], [0.5]),
            (LD.Coxian([1.0, 2.0], [0.4, 0.0]), [:rate_1, :rate_2], [1.0, 2.0]),
            (
                chain, [:rate_well_ill, :rate_ill_well, :rate_ill_dead],
                [0.2, 0.3, 0.1],
            ),
        )
        rows = parameter_rows(obj)
        @test names_of(rows) == names
        @test values_of(rows) == values
        @test all(r -> r.support == (0.0, Inf), rows)
        @test all(r -> r.prior isa Distribution, rows)
        @test _flat_length(obj) == length(rows)
        @test reconstruct_rows(obj, values) == obj
    end
    rebuilt = reconstruct_rows(chain, [0.5, 0.6, 0.7])
    @test LD.parameters(rebuilt).rates == [0.5, 0.6, 0.7]
    @test_throws ArgumentError reconstruct_rows(chain, [0.5])
end

@testitem "a PhaseType has rows for weights, rates and exits" setup = [
    Fits, Lowered,
] begin
    rows = parameter_rows(three_phase)
    @test names_of(rows) == [
        :alpha_1, :alpha_2, :rate_1_2, :rate_1_3, :rate_2_3,
        :exit_1, :exit_2, :exit_3,
    ]
    @test values_of(rows) == [0.4, 0.6, 1.0, 1.0, 0.5, 1.0, 1.5, 1.0]
    @test all(r -> r.prior isa Distribution, rows)
    # One starting phase has no weight to fit, and an absent transition or exit
    # stays absent, also where a row only sums to zero within rounding.
    @test names_of(parameter_rows(two_phase)) == [:rate_1_2, :exit_2]
    rounded = LD.PhaseType(
        [1.0, 0.0, 0.0], [-0.3 0.1 0.2; 0.0 -1.0 1.0; 0.0 0.0 -2.0]
    )
    @test !iszero(sum(rounded.S[1, :]))
    @test names_of(parameter_rows(rounded)) ==
        [:rate_1_2, :rate_1_3, :rate_2_3, :exit_3]
    # A rate or weight of zero takes out its own name and moves no other.
    for (i, j) in ((1, 2), (1, 3), (2, 3))
        S = copy(three_phase.S)
        S[i, i] += S[i, j]
        S[i, j] = 0
        without = LD.PhaseType(three_phase.α, S)
        @test names_of(parameter_rows(without)) ==
            filter(!=(Symbol(:rate_, i, :_, j)), names_of(rows))
    end
    late = LD.PhaseType([0.0, 0.4, 0.6], three_phase.S)
    @test names_of(parameter_rows(late))[1:2] == [:alpha_2, :alpha_3]
    states = ctmc(:well => (:ill => 0.0), :ill => (:well => 0.3, :dead => 0.1))
    @test names_of(parameter_rows(states)) == [:rate_ill_well, :rate_ill_dead]

    for pt in (two_phase, three_phase)
        rebuilt = reconstruct_rows(pt, values_of(parameter_rows(pt)))
        @test rebuilt.α ≈ pt.α
        @test rebuilt.S ≈ pt.S
    end
    rebuilt = reconstruct_rows(
        three_phase, [1.0, 3.0, 2.0, 1.0, 1.5, 0.5, 1.0, 1.0]
    )
    @test rebuilt.α == [0.25, 0.75, 0.0]
    @test rebuilt.S == [-3.5 2.0 1.0; 0.0 -2.5 1.5; 0.0 0.0 -1.0]
    @test_throws DimensionMismatch reconstruct_rows(three_phase, [1.0, 2.0])
end

@testitem "a PhaseTypeDist keeps its occurrence and is fitted" setup = [
    Fits, Lowered, OptimFit,
] begin
    using Random

    d = LD.PhaseTypeDist(two_phase, 0.8)
    rows = parameter_rows(d)
    @test names_of(rows) == [:rate_1_2, :exit_2, :occurrence]
    @test rows[3].prior === nothing
    @test _flat_length(d) == 2
    rebuilt = reconstruct_rows(d, [3.0, 1.5])
    @test rebuilt.occurrence == 0.8
    @test rebuilt.pt.S == [-3.0 3.0; 0.0 -1.5]
    expected = LD.PhaseTypeDist(
        LD.PhaseType([1.0, 0.0], [-3.0 3.0; 0.0 -1.5]), 0.8
    )
    @test logpdf(rebuilt, 1.7) == logpdf(expected, 1.7)

    rng = Xoshiro(3)
    data = [sum(rand.(rng, Exponential.([1 / 3.0, 1 / 1.5]))) for _ in 1:600]
    fitted = optim_fit(
        InferenceAdapters.uncertain(LD.PhaseTypeDist(two_phase, 1.0)), data;
        method = NelderMead(),
        options = Optim.Options(; iterations = 400)
    )
    @test fitted isa LD.PhaseTypeDist
    # The two rates can come back in either order.
    @test sort([-fitted.pt.S[1, 1], -fitted.pt.S[2, 2]]) ≈ [1.5, 3.0] atol = 0.8
end

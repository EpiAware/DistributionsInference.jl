# PACKAGE-OWNED — scaffold writes this once and never overwrites it.
#
# AD-fixture registry implementing the EpiAwarePackageTools `ADRegistry`
# contract: scenarios (each with a ForwardDiff reference), a backend list, and
# broken/skip bookkeeping. The shared harness, driven from `test/ad/setup.jl`,
# consumes these, and the AD-backends docs page renders its support table and
# benchmark from the same set.
#
# The scenarios cover the four public differentiable paths, so a
# backend-specific regression in any of them reds the matrix rather than only
# the engine's own hot path: the engine's `logdensity` over several
# fit-protocol objects; `to_constrained` composed with it, the
# unconstrained-scale target a sampler differentiates, covering the
# `Bijectors` extension's log, identity and logit links; both paths over a
# `ComposedDistributions` tree; and `to_turing`'s model through
# `LogDensityProblems`, the `DynamicPPL` extension's `Vector{Real}` path into
# `reconstruct_rows`.
# The readback is absent: it maps a sampled chain onto an object, so there is no
# parameter vector to differentiate.
module ADFixtures

using ADTypes: AutoForwardDiff, AutoReverseDiff, AutoMooncake,
    AutoMooncakeForward, AutoEnzyme
using DifferentiationInterface: DifferentiationInterface, Constant
import DifferentiationInterfaceTest as DIT
import ForwardDiff, ReverseDiff, Enzyme, Mooncake
using InferenceAdapters
using EpiAwareADTools: EpiAwareADTools
using Distributions: Distributions, Beta, Binomial, Exponential, Gamma,
    InverseGaussian, LogNormal, MvNormal, NegativeBinomial, Normal,
    Poisson, Weibull, mean,
    cdf, logpdf, product_distribution, truncated
# Loading `Bijectors` and `DynamicPPL` here is what puts
# `InferenceAdaptersBijectorsExt` and `InferenceAdaptersDynamicPPLExt`
# in the session, so the scenarios below
# differentiate through the extensions themselves rather than through
# core-only code paths.
using Bijectors: Bijectors
using CensoredDistributions: CensoredDistributions, double_interval_censored,
    interval_censored
using ModifiedDistributions: ModifiedDistributions, affine, modify
using ReparameterisedDistributions: ReparameterisedDistributions, reparameterise
using ModifiedDistributions: piecewise_effect, thin
using ConvolvedDistributions: ConvolvedDistributions, compound, convolved,
    difference
using ComposedDistributions: ComposedDistributions, compose, pool,
    resolve, sequential, shared, uncertain
using DynamicPPL: DynamicPPL
using LoweredDistributions: LoweredDistributions, PhaseType, PhaseTypeDist
using LogDensityProblems: LogDensityProblems

export scenarios, backends, broken_scenario_names,
    backend_broken_scenarios, backend_skip_scenarios, benchmark_scenario_names,
    replay_points

# --- Fit-protocol fixtures -------------------------------------------------
#
# Every estimated field is generically typed (`shape::S`, not
# `shape::Float64`): a concrete field cannot hold a tracer number and is
# rejected up front by the engine's own guard.

# One estimated parameter: a Gamma leaf with the shape estimated and the
# scale fixed.
struct GammaFit{T <: Real}
    shape::T
    scale::T
end

Distributions.logpdf(d::GammaFit, y::Real) = logpdf(Gamma(d.shape, d.scale), y)

function InferenceAdapters.parameter_rows(d::GammaFit)
    return [
        (
            name = :shape, value = d.shape,
            prior = LogNormal(log(2.0), 0.2), support = (0.0, Inf),
        ),
        (
            name = :scale, value = d.scale, prior = nothing,
            support = (0.0, Inf),
        ),
    ]
end

function InferenceAdapters.reconstruct_rows(d::GammaFit, x::AbstractVector)
    return GammaFit(x[1], oftype(x[1], d.scale))
end

# TWO estimated parameters, both on the positive line: the shape and the
# scale of the same Gamma. The two rows share a family but not a value, so a
# backend that silently collapses a multi-parameter gradient onto one
# coordinate (or transposes the two) disagrees with the ForwardDiff
# reference.
struct GammaShapeScaleFit{S <: Real, C <: Real}
    shape::S
    scale::C
end

function Distributions.logpdf(d::GammaShapeScaleFit, y::Real)
    return logpdf(Gamma(d.shape, d.scale), y)
end

function InferenceAdapters.parameter_rows(d::GammaShapeScaleFit)
    return [
        (
            name = :shape, value = d.shape,
            prior = LogNormal(log(2.0), 0.3), support = (0.0, Inf),
        ),
        (
            name = :scale, value = d.scale,
            prior = LogNormal(log(1.5), 0.3), support = (0.0, Inf),
        ),
    ]
end

function InferenceAdapters.reconstruct_rows(
        d::GammaShapeScaleFit, x::AbstractVector
    )
    return GammaShapeScaleFit(x[1], x[2])
end

# Two estimated parameters under DIFFERENT support constraints: a location on
# the whole line (an unconstrained `Normal` prior, whose bijector is the
# identity) and a positive scale under a truncated-`Normal` prior (the family
# `default_prior` itself produces, whose bijector is a log link). This is the
# one scenario family whose unconstrained transform mixes an identity row
# with a linked row.
struct NormalFit{M <: Real, S <: Real}
    mu::M
    sigma::S
end

Distributions.logpdf(d::NormalFit, y::Real) = logpdf(Normal(d.mu, d.sigma), y)

function InferenceAdapters.parameter_rows(d::NormalFit)
    return [
        (
            name = :mu, value = d.mu, prior = Normal(0.0, 2.0),
            support = (-Inf, Inf),
        ),
        (
            name = :sigma, value = d.sigma,
            prior = truncated(Normal(1.0, 1.0); lower = 0.0),
            support = (0.0, Inf),
        ),
    ]
end

function InferenceAdapters.reconstruct_rows(
        d::NormalFit, x::AbstractVector
    )
    return NormalFit(x[1], x[2])
end

# A `[0, 1]`-support estimated parameter: a Beta likelihood in its mean /
# concentration parameterisation, so `p` lives on the unit interval under a
# `Beta` prior (a logit link) while `kappa` stays positive under a
# `LogNormal` prior (a log link). Both the likelihood's own `logbeta` terms
# and the logit transform are paths no Gamma or Normal scenario reaches.
struct UnitIntervalFit{P <: Real, K <: Real}
    p::P
    kappa::K
end

function Distributions.logpdf(d::UnitIntervalFit, y::Real)
    return logpdf(Beta(d.p * d.kappa, (1 - d.p) * d.kappa), y)
end

function InferenceAdapters.parameter_rows(d::UnitIntervalFit)
    return [
        (
            name = :p, value = d.p, prior = Beta(2.0, 2.0),
            support = (0.0, 1.0),
        ),
        (
            name = :kappa, value = d.kappa,
            prior = LogNormal(log(5.0), 0.3), support = (0.0, Inf),
        ),
    ]
end

function InferenceAdapters.reconstruct_rows(
        d::UnitIntervalFit, x::AbstractVector
    )
    return UnitIntervalFit(x[1], x[2])
end

# Array rows: a random walk whose steps have one prior over the whole vector,
# and a matrix with its own prior for each element.
struct ArrayFit{S <: Real, V <: AbstractVector, M <: AbstractMatrix}
    sigma::S
    z::V
    w::M
end

function Distributions.logpdf(d::ArrayFit, y::AbstractVector{<:Real})
    walk = cumsum(d.sigma .* d.z)
    lp = zero(eltype(walk))
    for i in eachindex(y)
        lp += logpdf(Poisson(exp(walk[i]) * sum(view(d.w, i, :))), y[i])
    end
    return lp
end

function InferenceAdapters.parameter_rows(d::ArrayFit)
    priors = [LogNormal(0.1 * (i + j), 0.3) for i in axes(d.w, 1), j in 1:2]
    return [
        (
            name = :sigma, value = d.sigma, prior = LogNormal(-1.0, 0.5),
            support = (0.0, Inf),
        ),
        (
            name = :z, value = d.z,
            prior = MvNormal(zeros(length(d.z)), [1.0 0.3; 0.3 1.0]),
            support = (-Inf, Inf), labels = ["first", "second"],
        ),
        (
            name = :w, value = d.w, prior = product_distribution(priors),
            support = (0.0, Inf),
        ),
    ]
end

function InferenceAdapters.reconstruct_rows(
        d::ArrayFit, x::AbstractVector
    )
    return ArrayFit(x[1], x[2:3], reshape(x[4:7], 2, 2))
end

# A series with no prior of its own, scored in a loop.
struct Series{V <: AbstractVector}
    values::V
end
InferenceAdapters.parameter_rows(d::Series) = [
    (name = :values, value = d.values, prior = nothing, support = (0.0, Inf)),
]
InferenceAdapters.estimated_rows(d::Series) =
    InferenceAdapters.parameter_rows(d)
InferenceAdapters.reconstruct_rows(::Series, x::AbstractVector) =
    Series(collect(x))
function _series_loglik(d::Series, ys)
    total = zero(eltype(d.values))
    for i in eachindex(ys)
        total -= (d.values[i] - ys[i])^2 / 2
    end
    return total
end

# A prior of a type that no package knows, over the whole real line.
struct FirstHeavy <: Distributions.ContinuousMultivariateDistribution
    n::Int
end
Base.length(d::FirstHeavy) = d.n
Distributions._rand!(
    rng::Distributions.AbstractRNG, ::FirstHeavy, x::AbstractVector{<:Real}
) = map!(_ -> randn(rng), x, x)
function Distributions._logpdf(d::FirstHeavy, x::AbstractVector{<:Real})
    total = logpdf(Distributions.TDist(3), x[1])
    for i in 2:d.n
        total += logpdf(Normal(), x[i])
    end
    return total
end
InferenceAdapters.prior_limits(::FirstHeavy) = (-Inf, Inf)
struct Slopes{P}
    n::Int
    prior::P
end
Slopes(n) = Slopes(n, FirstHeavy(n))
InferenceAdapters.parameter_rows(d::Slopes) = [
    (
        name = :slopes, value = zeros(d.n), prior = d.prior,
        support = (-Inf, Inf),
    ),
    (
        name = :sigma, value = 1.0, prior = LogNormal(0.0, 0.5),
        support = (0.0, Inf),
    ),
]
InferenceAdapters.reconstruct_rows(d::Slopes, x::AbstractVector) =
    (; mean = sum(view(x, 1:d.n)), sigma = x[d.n + 1])
slopes_fits() = (
    "a prior over the real line" => Slopes(3),
    "three types of prior" => Slopes(
        3, [
            2.5 * Distributions.TDist(3), truncated(Normal(); lower = 0.0),
            Distributions.Uniform(-1.0, 2.0),
        ]
    ),
)
function _slopes_loglik(law, y)
    total = zero(law.mean)
    for v in y
        total += logpdf(Normal(law.mean, law.sigma), v)
    end
    return total
end

# Parts of a model with priors given by name: a delay with a known number, an
# array with one value known and a joint prior over two others, and a number.
function named_model()
    slopes = InferenceAdapters.uncertain(
        Slopes(4, Normal()), (:slopes, 2) => 0.3,
        (:slopes, 4) => Distributions.TDist(3),
        [(:slopes, 1), (:slopes, 3)] =>
            Distributions.MvNormal([0.1, 0.2], [1.0 0.3; 0.3 0.8])
    )
    delay = InferenceAdapters.uncertain(
        Distributions.Gamma, :alpha => LogNormal(0.7, 0.2); theta = 1.5
    )
    return InferenceAdapters.uncertain(
        (; delay, slopes, shift = 1.0, fixed = Normal()),
        :shift => LogNormal(0.0, 1.0)
    )
end
function _named_loglik(model, data)
    total = _slopes_loglik(model.slopes, data.values)
    for y in data.delays
        total += logpdf(model.delay, y)
    end
    return total + logpdf(model.fixed, model.shift)
end
_named_data() = (; values = _NORMAL_DATA, delays = [1.0, 2.5, 4.0])

# A model of two outputs that share a delay, as functions of their arguments:
# reports by day, of cases that another function gives, and delays of people.
function _reports(; cases, delay, s, days)
    chance(k) = cdf(delay, k + 1.0) - cdf(delay, k)
    return [Normal(cases[d.day] * chance(d.wait), s) for d in days]
end
_weekly(; base, share) = base .* share
_joined(; counts, delay, people) =
    (; counts = _reports(; delay, counts...), people = fill(delay, people))
function function_model()
    (; uncertain) = InferenceAdapters
    share = Distributions.product_distribution(
        fill(Distributions.Gamma(2.0, 0.5), 4)
    )
    cases = uncertain(_weekly, :share => share; base = [10.0, 20.0, 30.0, 40.0])
    delay = uncertain(
        LogNormal, :mu => Normal(1.0, 1.0),
        :sigma => Distributions.Exponential(0.5)
    )
    days = [(; day, wait) for day in 1:4 for wait in 1.0:3.0]
    return uncertain(
        _joined; delay, people = 3, counts = (; cases, s = 0.5, days)
    )
end
# A matrix of times with one prior, whose laws differ.
_changed(; times, spread) =
    [Normal(sum(abs2, view(times, :, j)), spread) for j in axes(times, 2)]
function matrix_model()
    (; uncertain) = InferenceAdapters
    laws = [Distributions.Gamma(i + j, 1.0) for i in 1:3, j in 1:2]
    return uncertain(
        _changed, :times => Distributions.product_distribution(laws),
        :spread => Distributions.Exponential(0.5)
    )
end

# A type as a part of a model. Two of its fields share a prior, and the third is
# known and has the type of the other two.
struct Trend{T <: Real}
    start::T
    slope::T
    spread::T
end
_followed(; trend, days, scale) = [
    Normal(trend.start + trend.slope * day, scale * trend.spread)
        for day in days
]
function joint_model()
    (; uncertain) = InferenceAdapters
    both = Distributions.MvNormal([1.0, 0.2], [1.0 0.3; 0.3 0.5])
    return uncertain(
        _followed, :scale => Distributions.Exponential(0.5);
        trend = uncertain(Trend, [:start, :slope] => both; spread = 2.0),
        days = 1:4
    )
end

_function_data() = (; counts = collect(1.0:12.0), people = [1.5, 2.0, 4.0])

# Fitted values beside data that the likelihood reads: an array and a table.
struct Levels
    n::Int
end
InferenceAdapters.parameter_rows(d::Levels) =
    InferenceAdapters.parameter_rows(Slopes(d.n, Normal()))
InferenceAdapters.reconstruct_rows(d::Levels, x::AbstractVector) =
    (; slopes = exp.(x[1:d.n]), sigma = x[d.n + 1])
function beside_data_model()
    return (;
        slopes = Levels(4), share = fill(0.9, 4),
        table = [(; i, weight = 0.1i) for i in 1:4],
    )
end
function _beside_loglik(model, data)
    total = 0.0
    for row in model.table
        rate = model.share[row.i] * model.slopes.slopes[row.i]
        spread = row.weight + model.slopes.sigma
        total += logpdf(Normal(rate, spread), data[row.i])
    end
    return total
end

# A law with a default prior for every parameter.
_unknown(law) = InferenceAdapters.uncertain(law)

# --- Scenario construction -------------------------------------------------

# ForwardDiff reference gradient for a scenario function.
#
# Every scenario's reference comes from this one backend, so a green matrix is
# evidence about BACKENDS, not a correctness proof for the target: a wrong but
# differentiable target (a dropped `logjac` or prior term) would have all six
# agree on the same wrong function. The values are pinned by the ordinary
# suite — `test/bijectors_ext.jl`, `test/engine.jl`, `test/turing_ext.jl`.
function _reference(f, θ, contexts)
    return DifferentiationInterface.gradient(
        f, AutoForwardDiff(), θ, contexts...
    )
end

# One `DIT.Scenario`, with the ForwardDiff reference attached only when the
# caller asked for it (the docs page renders the scenario list without paying
# for a reference gradient it never compares against).
function _scenario(f, θ, contexts, name::String; with_reference::Bool)
    prep_args = (; x = θ, contexts = contexts)
    res1 = with_reference ? _reference(f, θ, contexts) : nothing
    return res1 === nothing ?
        DIT.Scenario{:gradient, :out}(
            f, θ, contexts...;
            prep_args = prep_args, name = name
        ) :
        DIT.Scenario{:gradient, :out}(
            f, θ, contexts...;
            res1 = res1, prep_args = prep_args, name = name
        )
end

# The engine's own hot path: the gradient of `logdensity(prob, x)`, flowing
# through the per-row prior sum, `reconstruct_rows`, and the data likelihood.
_engine_target(x, prob) = InferenceAdapters.logdensity(prob, x)

# A lowered phase type rebuilt from the flat vector and scored at one time. The
# template is the `PhaseType` itself: reading it out of a constant
# `PhaseTypeDist` argument needs runtime activity under Enzyme.
function _phase_type_logpdf(x, template, t)
    law = PhaseTypeDist(
        InferenceAdapters.reconstruct_rows(template, x), 1.0
    )
    return logpdf(law, t)
end
function _phase_type_cdf(x, template, t)
    law = PhaseTypeDist(
        InferenceAdapters.reconstruct_rows(template, x), 1.0
    )
    return cdf(law, t)
end

# The unconstrained-scale target a sampler or optimiser differentiates:
# `to_constrained` (the `Bijectors` extension) composed with the core
# `logdensity`, plus the transform's log-Jacobian.
function _unconstrained_target(z, prob)
    x, logjac = InferenceAdapters.to_constrained(prob, z)
    return InferenceAdapters.logdensity(prob, x) + logjac
end

# The turing model `to_turing` builds (the `DynamicPPL`
# extension), reached through the same `LogDensityProblems` interface a
# gradient-based sampler uses. The model threads the draw through an
# abstractly-typed `Vector{Real}` before `reconstruct_rows`, a path no other
# scenario takes.
#
# Its reference gradient is ForwardDiff over this target, like every other
# scenario, so the matrix only checks that the six backends agree on the
# turing model. What ties the model to `logdensity(prob, x)` is
# `test/turing_ext.jl`, whose "model log-density equals logdensity" items
# compare both the value and the ForwardDiff gradient of the two.
_turing_target(x, ldf) = LogDensityProblems.logdensity(ldf, x)

# Gamma-distributed observations, shared by the Gamma-family scenarios.
const _GAMMA_DATA = [0.5, 1.2, 2.5, 3.8, 5.1]
const _COUNT_DATA = [0, 1, 3, 0, 2, 5, 1, 0, 0, 4]
# Real-line observations for the Normal-family scenarios.
const _NORMAL_DATA = [-0.8, 0.3, 1.4, 0.9, -0.2]
# Event-keyed records of a tree truncated on `admit`, each with its follow-up.
const _TRUNCATED_TREE_DATA = [
    (infection = 0.0, onset = 3.0, admit = 4.5, obs_time = 12.0),
    (infection = 0.0, onset = 2.5, admit = 3.5, obs_time = 10.0),
]
# Unit-interval observations for the Beta-family scenarios.
const _UNIT_DATA = [0.21, 0.44, 0.63, 0.37, 0.55]
# Per-edge records for the two-leaf composed tree.
const _COMPOSED_DATA = [[0.5, 2.0], [1.0, 3.0], [0.8, 1.7]]
# Observations shifted off zero for the affine leaf, whole-day counts for the
# interval-censored delays, and per-edge records for a composed tree with a
# censored leaf.
const _AFFINE_DATA = [1.0, 1.7, 3.1, 4.5, 6.2]
const _CENSORED_DATA = [1.0, 2.0, 2.0, 3.0, 5.0, 4.0]
const _CENSORED_TREE_DATA = [[2.0, 1.5], [1.0, 2.5], [3.0, 0.9]]

# A two-leaf `ComposedDistributions` tree with BOTH leaves uncertain, so the
# extension's `parameter_rows`/`reconstruct_rows` translation is differentiated
# through at a genuine multi-parameter flat vector rather than a single
# coordinate. The two leaves carry DIFFERENT prior families (`LogNormal` vs a
# truncated `Normal`) so the tree's `flat_priors` is abstractly typed, the
# same shape `to_constrained` builds its per-row bijector list from.
function _composed_tree()
    return compose(
        (
            onset_admit = uncertain(
                Gamma(2.0, 1.0), :alpha => LogNormal(log(2.0), 0.2)
            ),
            admit_death = uncertain(
                Gamma(3.0, 1.5),
                :alpha => truncated(Normal(3.0, 0.5); lower = 0.0)
            ),
        )
    )
end

# Two leaves whose shapes share a centred population.
function _centred_pool_tree()
    region() = pool(:region, LogNormal(log(2.0), 0.3); noncentred = false)
    return compose(
        (
            north = uncertain(Gamma(2.0, 1.0), :alpha => region()),
            south = uncertain(Gamma(2.0, 1.0), :alpha => region()),
        )
    )
end

@doc raw"""
    scenarios(; with_reference = false, category = :marginal)

The AD gradient scenarios. Each is a `DIT.Scenario{:gradient, :out}` whose
`res1` carries a ForwardDiff reference when `with_reference = true`. Use
`category` to select a scenario group (e.g. `:marginal` vs `:latent`); every
scenario here sits in the single `:marginal` group.
"""
function scenarios(; with_reference::Bool = false, category::Symbol = :marginal)
    category === :quadrature && return _quadrature_scenarios(; with_reference)
    category === :dynamicppl && return _dynamicppl_scenarios(; with_reference)
    out = DIT.Scenario{:gradient, :out}[]
    scen(f, θ, contexts, name) = push!(
        out,
        _scenario(f, θ, contexts, name; with_reference = with_reference)
    )

    # --- The engine, one estimated parameter ------------------------------
    one_param = InferenceAdapters.to_logdensity(
        GammaFit(2.0, 1.0), _GAMMA_DATA
    )
    scen(
        _engine_target, [2.0], (Constant(one_param),),
        "fit-protocol engine logdensity"
    )

    # The rows a part of a larger model draws, joined to one vector.
    flat(rows) = sum(abs2, InferenceAdapters._flatten(rows))
    scen(
        x -> flat((x[1], view(x, 2:3), x[4], view(x, 5:6))),
        collect(1.0:6.0), (), "rows of numbers and arrays in turn"
    )
    scen(
        x -> flat((x[1:2], view(x, 3:6))), collect(1.0:6.0), (),
        "rows of different kinds of array"
    )
    scen(
        x -> flat(ntuple(i -> x[i], Val(40))), collect(1.0:40.0), (),
        "forty rows of numbers"
    )

    # The `xlogy` edge case: a shape of 1 sends a nonzero cotangent into the
    # `iszero(x)` branch of `LogExpFunctions.xlogy` inside
    # `Distributions.gammalogpdf`, where Mooncake alone derives `0` instead of
    # `log(y)`. EpiAwareADTools has the rules that fix it, and this checks that
    # they reach here.
    scen(
        _engine_target, [1.0], (Constant(one_param),),
        "fit-protocol engine logdensity (shape at 1.0, xlogy edge case)"
    )

    # --- The engine, several estimated parameters -------------------------
    two_gamma = InferenceAdapters.to_logdensity(
        GammaShapeScaleFit(2.0, 1.5), _GAMMA_DATA
    )
    scen(
        _engine_target, [2.2, 1.3], (Constant(two_gamma),),
        "engine logdensity (Gamma shape and scale estimated)"
    )

    # Rows that hold whole numbers beside decimals, read by a likelihood.
    surveys = [
        (first = 1, last = 2, error = 0.12), (first = 2, last = 4, error = 0.3),
    ]
    function survey_loglik(d, rows)
        lp = zero(d.shape)
        for row in rows
            middle = (row.first + row.last) / 2
            lp += logpdf(Normal(d.shape * d.scale, row.error), middle)
        end
        return lp
    end
    for (label, priors) in (("with", true), ("without", false))
        survey_prob = InferenceAdapters.to_logdensity(
            GammaShapeScaleFit(2.0, 1.5), surveys; loglik = survey_loglik,
            priors
        )
        scen(
            _engine_target, [1.2, 1.3], (Constant(survey_prob),),
            "engine logdensity (rows of mixed numbers, $label priors)"
        )
    end

    # The likelihood alone, for one number of each kind of range and an array.
    without(obj, data; kwargs...) = InferenceAdapters.to_logdensity(
        obj, data; priors = false, kwargs...
    )
    for (label, obj, data, point) in (
            (
                "Gamma", GammaShapeScaleFit(2.0, 1.5), _GAMMA_DATA, [2.2, 1.3],
            ),
            ("Normal", NormalFit(0.0, 1.0), _NORMAL_DATA, [0.35, 1.2]),
            (
                "unit interval", UnitIntervalFit(0.4, 5.0), _UNIT_DATA,
                [0.45, 6.0],
            ),
            (
                "array rows", ArrayFit(0.3, zeros(2), ones(2, 2)), [[2, 4]],
                [0.4, 0.2, -0.3, 1.1, 0.8, 1.3, 0.9],
            ),
        )
        scen(
            _engine_target, point, (Constant(without(obj, data)),),
            "engine logdensity without priors ($label)"
        )
        scen(
            _engine_target, point,
            (Constant(without(obj, data; unconstrained = true)),),
            "unconstrained logdensity without priors ($label)"
        )
    end

    # A fitted result as the prior of a second fit, over each kind of range and
    # over one part of a tree.
    wobble(n) = [sin(i * k) / 5 for i in 1:n, k in 1:20]
    law_near(obj, z) = InferenceAdapters.to_parameter_distribution(
        InferenceAdapters.to_logdensity(
            obj, nothing; loglik = (law, data) -> 0.0, unconstrained = true
        ), z .+ wobble(length(z))
    )
    shape_scale = Gamma(2.0, 1.5)
    for (label, obj, law, data, point) in (
            (
                "Gamma", shape_scale,
                law_near(_unknown(shape_scale), [0.7, 0.3]),
                _GAMMA_DATA, [2.2, 1.3],
            ),
            (
                "Beta", UnitIntervalFit(0.4, 5.0),
                law_near(UnitIntervalFit(0.4, 5.0), [-0.4, 1.6]), _UNIT_DATA,
                [0.45, 6.0],
            ),
            (
                "array rows with labels", ArrayFit(0.3, zeros(2), ones(2, 2)),
                law_near(
                    ArrayFit(0.3, zeros(2), ones(2, 2)),
                    [-1.0, 0.1, 0.2, 0.0, 0.1, -0.1, 0.2]
                ),
                [[2, 4]], [0.4, 0.2, -0.3, 1.1, 0.8, 1.3, 0.9],
            ),
            (
                "a centred pool", _centred_pool_tree(),
                law_near(_centred_pool_tree(), [0.6, 0.8]), _COMPOSED_DATA,
                [1.9, 2.3],
            ),
            (
                "one leaf of a tree",
                compose(
                    (
                        first = uncertain(
                            Gamma(2.0, 1.0), :alpha => LogNormal(0.7, 0.2)
                        ),
                        second = uncertain(
                            shape_scale, :alpha => LogNormal(),
                            :theta => LogNormal()
                        ),
                    )
                ),
                :second => law_near(_unknown(shape_scale), [0.7, 0.3]),
                _COMPOSED_DATA,
                [2.0, 2.2, 1.3],
            ),
        )
        prob = InferenceAdapters.to_logdensity(
            InferenceAdapters.uncertain(obj, law), data
        )
        scen(
            _engine_target, point, (Constant(prob),),
            "engine logdensity with a joint prior ($label)"
        )
        scen(
            _unconstrained_target,
            InferenceAdapters.to_unconstrained(prob, point),
            (Constant(prob),),
            "unconstrained logdensity with a joint prior ($label)"
        )
    end

    for (label, slopes) in slopes_fits()
        slopes_prob = InferenceAdapters.to_logdensity(
            slopes, _NORMAL_DATA; loglik = _slopes_loglik
        )
        scen(
            _engine_target, [0.3, 0.2, 0.5, 1.2], (Constant(slopes_prob),),
            "engine logdensity ($label)"
        )
        scen(
            _unconstrained_target, [0.3, -0.2, 0.5, 0.2],
            (Constant(slopes_prob),), "unconstrained logdensity ($label)"
        )
    end

    named_prob = InferenceAdapters.to_logdensity(
        named_model(), _named_data(); loglik = _named_loglik
    )
    scen(
        _engine_target, [2.0, 0.3, 0.2, 0.5, 1.2, 0.8], (Constant(named_prob),),
        "engine logdensity (priors by name)"
    )
    scen(
        _unconstrained_target, [0.5, 0.3, -0.2, 0.5, 0.2, 0.1],
        (Constant(named_prob),), "unconstrained logdensity (priors by name)"
    )
    beside_prob = InferenceAdapters.to_logdensity(
        beside_data_model(), [0.2, 1.1, -0.3, 0.7]; loglik = _beside_loglik
    )
    scen(
        _engine_target, [0.4, -0.2, 0.3, 0.8, 0.6], (Constant(beside_prob),),
        "engine logdensity (fitted values beside data)"
    )
    function_prob = InferenceAdapters.to_logdensity(
        function_model(), _function_data()
    )
    scen(
        _engine_target, [0.9, 0.6, 0.7, 1.2, 0.9, 1.1],
        (Constant(function_prob),), "engine logdensity (a function model)"
    )
    scen(
        _unconstrained_target, [0.9, -0.5, -0.3, 0.2, -0.1, 0.1],
        (Constant(function_prob),),
        "unconstrained logdensity (a function model)"
    )
    matrix_prob = InferenceAdapters.to_logdensity(matrix_model(), [30.0, 60.0])
    scen(
        _engine_target, [1.5, 3.0, 4.2, 2.8, 4.1, 5.3, 0.9],
        (Constant(matrix_prob),), "engine logdensity (a matrix with one prior)"
    )
    scen(
        _unconstrained_target, [0.4, 1.1, 1.4, 1.0, 1.4, 1.7, -0.1],
        (Constant(matrix_prob),),
        "unconstrained logdensity (a matrix with one prior)"
    )
    joint_prob = InferenceAdapters.to_logdensity(
        joint_model(), [1.0, 2.0, 1.5, 3.0]
    )
    scen(
        _engine_target, [0.9, 0.8, 0.4], (Constant(joint_prob),),
        "engine logdensity (fields that share a prior)"
    )
    scen(
        _unconstrained_target, [-0.1, 0.8, 0.4], (Constant(joint_prob),),
        "unconstrained logdensity (fields that share a prior)"
    )

    normal_prob = InferenceAdapters.to_logdensity(
        NormalFit(0.0, 1.0), _NORMAL_DATA
    )
    scen(
        _engine_target, [0.35, 1.2], (Constant(normal_prob),),
        "engine logdensity (Normal location and scale estimated)"
    )

    unit_prob = InferenceAdapters.to_logdensity(
        UnitIntervalFit(0.4, 5.0), _UNIT_DATA
    )
    scen(
        _engine_target, [0.45, 6.0], (Constant(unit_prob),),
        "engine logdensity (unit-interval mean and concentration estimated)"
    )

    array_prob = InferenceAdapters.to_logdensity(
        ArrayFit(0.3, zeros(2), ones(2, 2)), [[2, 4]]
    )
    array_point = [0.4, 0.2, -0.3, 1.1, 0.8, 1.3, 0.9]
    scen(
        _engine_target, array_point, (Constant(array_prob),),
        "engine logdensity (array rows)"
    )
    scen(
        _unconstrained_target, array_point, (Constant(array_prob),),
        "unconstrained logdensity (array rows)"
    )

    # --- The `Bijectors` extension's unconstrained transform --------------
    # The same `xlogy` edge case as above, reached through `to_constrained`
    # instead of directly: `z = 0.0` maps to `shape = exp(0) = 1.0`, so a
    # Mooncake-class `xlogy` regression inside the bijectors path is caught
    # here rather than only on the engine's own hot path.
    scen(
        _unconstrained_target, [0.0], (Constant(one_param),),
        "unconstrained logdensity (shape at 1.0, xlogy edge case)"
    )

    # An identity link (the unconstrained `Normal` prior on `mu`) beside a
    # log link (the positive-truncated prior on `sigma`).
    scen(
        _unconstrained_target, [0.35, 0.2], (Constant(normal_prob),),
        "unconstrained logdensity (identity and log links)"
    )

    # A logit link (the `Beta` prior on the unit-interval `p`) beside a log
    # link (the `LogNormal` prior on `kappa`).
    scen(
        _unconstrained_target, [-0.2, 0.15], (Constant(unit_prob),),
        "unconstrained logdensity (logit and log links)"
    )

    # The `unconstrained = true` wrapper `to_logdensity` returns,
    # differentiated through its own `logdensity` (the Bijectors transform,
    # the per-row priors and the data likelihood in one call).
    wrapped_gamma = InferenceAdapters.to_logdensity(
        GammaShapeScaleFit(2.0, 1.5), _GAMMA_DATA; unconstrained = true
    )
    scen(
        _engine_target, [0.7, 0.2], (Constant(wrapped_gamma),),
        "unconstrained wrapper logdensity (Gamma shape and scale)"
    )
    # Priors of two types, on an identity and a log link.
    wrapped_lognormal = InferenceAdapters.to_logdensity(
        _unknown(LogNormal(0.5, 0.6)), _GAMMA_DATA; unconstrained = true
    )
    scen(
        _engine_target, [0.4, -0.3], (Constant(wrapped_lognormal),),
        "unconstrained wrapper logdensity (LogNormal)"
    )
    # A pool whose population is estimated, with its members on their own scale.
    population = uncertain(LogNormal(0.5, 0.3), :mu => Normal(0.5, 0.5))
    pooled(shape) = uncertain(
        Gamma(shape, 1.0), :alpha => pool(:g, population)
    )
    wrapped_pool = InferenceAdapters.to_logdensity(
        compose((north = pooled(1.8), south = pooled(2.2))), _COMPOSED_DATA;
        unconstrained = true
    )
    scen(
        _engine_target, [0.6, 0.2, -0.4], (Constant(wrapped_pool),),
        "unconstrained wrapper logdensity (non-centred pool)"
    )

    # --- The composed-distribution methods --------------------------------
    composed_prob = InferenceAdapters.to_logdensity(
        _composed_tree(), _COMPOSED_DATA
    )
    scen(
        _engine_target, [2.2, 3.1], (Constant(composed_prob),),
        "engine logdensity (ComposedDistributions tree)"
    )

    scen(
        _unconstrained_target, [0.7, 1.1], (Constant(composed_prob),),
        "unconstrained logdensity (ComposedDistributions tree)"
    )

    # A centred pool, whose rows `extra_logprior` scores and whose transform
    # comes from their support.
    centred_prob = InferenceAdapters.to_logdensity(
        _centred_pool_tree(), _COMPOSED_DATA
    )
    scen(
        _engine_target, [2.2, 3.1], (Constant(centred_prob),),
        "engine logdensity (centred pool)"
    )
    scen(
        _unconstrained_target, [0.7, 1.1], (Constant(centred_prob),),
        "unconstrained logdensity (centred pool)"
    )

    # --- The built-in rows for standard Distributions families -------------
    # A plain family is fittable with no hand-written methods
    # (`src/distributions.jl`), so each of these differentiates through the
    # package's own `parameter_rows`/`reconstruct_rows`.
    for (name, d, x, data) in (
            ("Gamma", Gamma(2.0, 1.5), [2.2, 1.3], _GAMMA_DATA),
            ("LogNormal", LogNormal(0.5, 0.6), [0.4, 0.7], _GAMMA_DATA),
            ("Weibull", Weibull(1.5, 2.0), [1.6, 2.1], _GAMMA_DATA),
            (
                "InverseGaussian", InverseGaussian(3.0, 2.0), [2.5, 1.7],
                _GAMMA_DATA,
            ),
            (
                "truncated InverseGaussian",
                truncated(InverseGaussian(3.0, 2.0); upper = 9.0), [2.5, 1.7],
                _GAMMA_DATA,
            ),
            ("Binomial, trials fixed", Binomial(9, 0.4), [0.3], _COUNT_DATA),
        )
        prob = InferenceAdapters.to_logdensity(_unknown(d), data)
        scen(
            _engine_target, x, (Constant(prob),),
            "built-in rows engine logdensity ($name)"
        )
        scen(
            _unconstrained_target, x, (Constant(prob),),
            "built-in rows unconstrained logdensity ($name)"
        )
    end

    # --- A modifier delegates to the law it wraps --------------------------
    affine_prob = InferenceAdapters.to_logdensity(
        affine(_unknown(Gamma(2.0, 1.5)); scale = 1.5, shift = 0.5),
        _AFFINE_DATA
    )
    scen(
        _engine_target, [2.2, 1.3], (Constant(affine_prob),),
        "modified leaf engine logdensity (affine Gamma)"
    )
    # A scale with a prior beside a known shift, alone and inside a convolution.
    scaled = InferenceAdapters.uncertain(
        affine(Gamma(2.0, 1.5); scale = 1.5, shift = 0.5),
        :alpha => LogNormal(0.7, 0.3), :scale => LogNormal(0.4, 0.3)
    )
    scaled_prob = InferenceAdapters.to_logdensity(scaled, _AFFINE_DATA)
    scen(
        _engine_target, [2.2, 1.3], (Constant(scaled_prob),),
        "modified leaf engine logdensity (affine Gamma, unknown scale)"
    )
    part_prob = InferenceAdapters.to_logdensity(
        convolved(scaled, Exponential(1.2)), _AFFINE_DATA
    )
    scen(
        _engine_target, [2.2, 1.3], (Constant(part_prob),),
        "convolved engine logdensity (affine part, unknown scale)"
    )
    reparameterised = InferenceAdapters.uncertain(
        reparameterise(Gamma; mean = 3.0, sd = 1.5),
        :mean => LogNormal(1.0, 0.3)
    )
    mean_prob = InferenceAdapters.to_logdensity(
        convolved(reparameterised, Exponential(1.2)), _AFFINE_DATA
    )
    scen(
        _engine_target, [2.2], (Constant(mean_prob),),
        "convolved engine logdensity (a part by its mean)"
    )
    thin_prob = InferenceAdapters.to_logdensity(
        _unknown(thin(Gamma(2.0, 1.5), 0.7)), _GAMMA_DATA
    )
    scen(
        _engine_target, [2.2, 1.3, 0.6], (Constant(thin_prob),),
        "modified leaf engine logdensity (thinned Gamma)"
    )

    # --- A censoring wrapper delegates to the delay it censors --------------
    interval_prob = InferenceAdapters.to_logdensity(
        _unknown(interval_censored(Gamma(2.0, 1.5), 1.0)), _CENSORED_DATA
    )
    scen(
        _engine_target, [2.2, 1.3], (Constant(interval_prob),),
        "censored leaf engine logdensity (interval-censored Gamma)"
    )
    double_prob = InferenceAdapters.to_logdensity(
        _unknown(
            double_interval_censored(
                Gamma(2.0, 1.5), Distributions.Uniform(0, 1);
                interval = 1.0
            )
        ),
        _CENSORED_DATA
    )
    scen(
        _engine_target, [2.2, 1.3], (Constant(double_prob),),
        "censored leaf engine logdensity (double-interval-censored Gamma)"
    )
    # Observations stop at a known horizon, the usual line list delay.
    truncated_double_censored_prob = InferenceAdapters.to_logdensity(
        _unknown(
            double_interval_censored(
                Gamma(2.0, 1.0), Distributions.Uniform(0, 1);
                interval = 1.0, upper = 10.0
            )
        ),
        _CENSORED_DATA
    )
    scen(
        _engine_target, [2.2, 1.3], (Constant(truncated_double_censored_prob),),
        "censored leaf engine logdensity (truncated double-interval Gamma)"
    )
    # The same for a chain of two delays, one of them uncertain.
    censored_chain_prob = InferenceAdapters.to_logdensity(
        double_interval_censored(
            sequential(
                :first => uncertain(
                    Gamma(2.0, 1.0), :alpha => LogNormal(0.0, 1.0)
                ),
                :second => LogNormal(0.5, 0.4)
            ),
            Distributions.Uniform(0, 1); interval = 1.0, upper = 10.0
        ),
        _CENSORED_DATA
    )
    scen(
        _engine_target, [2.2], (Constant(censored_chain_prob),),
        "censored chain engine logdensity (truncated double-interval)"
    )
    # Equal scales, where a fit of two `Gamma`s often starts.
    equal_scale_prob = InferenceAdapters.to_logdensity(
        _unknown(convolved(Gamma(2.0, 1.0), Gamma(3.0, 1.0))), _GAMMA_DATA
    )
    scen(
        _engine_target, [2.0, 1.0, 3.0, 1.0], (Constant(equal_scale_prob),),
        "convolved engine logdensity (Gammas of equal scale)"
    )

    # A hundred delays in whole days take eleven values between them, so each is
    # scored once and weighted by its count.
    daily = InferenceAdapters.to_logdensity(
        _unknown(
            double_interval_censored(
                Gamma(2.0, 1.5), Distributions.Uniform(0, 1); interval = 1.0
            )
        ),
        [mod(7.0 * i, 11.0) for i in 1:100]
    )
    scen(
        _engine_target, [2.2, 1.3], (Constant(daily),),
        "censored leaf engine logdensity (100 daily records)"
    )
    # --- A plain Convolved / Difference delegates to its components -----------
    # Closed-form components only: a numerically integrated convolution carries
    # quadrature noise (~1e-7 relative) above this suite's tolerance, and that
    # route is ConvolvedDistributions' own AD surface, not the codec's.
    sum_prob = InferenceAdapters.to_logdensity(
        _unknown(convolved(Normal(0.5, 0.8), Normal(0.4, 0.6))), _NORMAL_DATA
    )
    scen(
        _engine_target, [0.6, 0.9, 0.3, 0.7], (Constant(sum_prob),),
        "convolved engine logdensity (Normal + Normal)"
    )
    diff_prob = InferenceAdapters.to_logdensity(
        _unknown(difference(Normal(1.0, 1.2), Normal(0.2, 0.8))), _NORMAL_DATA
    )
    scen(
        _engine_target, [1.1, 1.0, 0.3, 0.9], (Constant(diff_prob),),
        "difference engine logdensity (Normal - Normal)"
    )
    # Cluster sizes with zeros and repeats, scored in one pass: counted when
    # most are repeats, and as they are otherwise.
    clusters = compound(
        Distributions.NegativeBinomial(2.0, 0.3), Distributions.Poisson(1.5)
    )
    for (label, sizes) in (
            ("counted", [7, 0, 3, 7, 0, 7, 3, 0]), ("each once", [4, 0, 9]),
        )
        prob = InferenceAdapters.to_logdensity(_unknown(clusters), sizes)
        scen(
            _engine_target, [1.7, 0.4, 1.2], (Constant(prob),),
            "compound engine logdensity (cluster sizes, $label)"
        )
    end
    # A shared component is one parameter set across nesting levels
    # (`reconstruct_rows` builds it once and reuses it).
    inc = shared(:inc, Normal(0.8, 0.9))
    shared_prob = InferenceAdapters.to_logdensity(
        _unknown(convolved(Normal(0.5, 0.8), difference(inc, inc))),
        _NORMAL_DATA
    )
    scen(
        _engine_target, [0.6, 0.9, 0.7, 1.0], (Constant(shared_prob),),
        "convolved engine logdensity (shared component)"
    )
    chosen = InferenceAdapters.uncertain(
        Gamma, :alpha => LogNormal(log(2.5), 0.3),
        :theta => LogNormal(0.4, 0.5)
    )
    chosen_prob = InferenceAdapters.to_logdensity(chosen, _GAMMA_DATA)
    scen(
        _engine_target, [2.2, 1.3], (Constant(chosen_prob),),
        "engine logdensity (chosen priors, Gamma)"
    )
    held_prob = InferenceAdapters.to_logdensity(
        InferenceAdapters.uncertain(chosen; alpha = 2.0), _GAMMA_DATA
    )
    scen(
        _engine_target, [1.3], (Constant(held_prob),),
        "engine logdensity (a known parameter, Gamma)"
    )
    # An uncertain delay is rebuilt inside a convolution at every step.
    inside_prob = InferenceAdapters.to_logdensity(
        convolved(chosen, Exponential(1.2)), _GAMMA_DATA
    )
    scen(
        _engine_target, [2.2, 1.3], (Constant(inside_prob),),
        "convolved engine logdensity (an uncertain part)"
    )
    # A negative binomial in its mean and dispersion, rows `:dispersion` and
    # `:mean`.
    negbin_prob = InferenceAdapters.to_logdensity(
        _unknown(
            reparameterise(NegativeBinomial; mean = 1.5, dispersion = 0.8)
        ),
        _COUNT_DATA
    )
    scen(
        _engine_target, [0.9, 1.7], (Constant(negbin_prob),),
        "engine logdensity (reparameterised negative binomial)"
    )
    # A hazard effect is fitted with the base law: a scalar effect, and the
    # multipliers of a piecewise effect (its breakpoints stay fixed).
    effect_prob = InferenceAdapters.to_logdensity(
        _unknown(modify(Weibull(1.5, 2.0), 0.3)), _GAMMA_DATA
    )
    scen(
        _engine_target, [1.8, 2.2, 0.4], (Constant(effect_prob),),
        "modified leaf engine logdensity (scalar hazard effect, Weibull)"
    )
    piecewise_prob = InferenceAdapters.to_logdensity(
        _unknown(
            modify(
                Weibull(1.5, 2.0),
                piecewise_effect(
                    ; breaks = [1.0, 3.0], multipliers = [1.0, 2.0, 0.5]
                )
            )
        ),
        _GAMMA_DATA
    )
    scen(
        _engine_target, [1.8, 2.2, 1.1, 2.4, 0.6], (Constant(piecewise_prob),),
        "modified leaf engine logdensity (piecewise hazard effect, Weibull)"
    )
    # An integrated hazard, shared by the records. The effect is small, so that
    # every record is still possible where a compiled tape is used again.
    integrated_prob = InferenceAdapters.to_logdensity(
        _unknown(
            modify(Gamma(2.0, 1.5), t -> -0.01 * exp(-t); link = identity)
        ),
        _GAMMA_DATA
    )
    scen(
        _engine_target, [1.8, 1.3], (Constant(integrated_prob),),
        "modified leaf engine logdensity (function hazard effect, Gamma)"
    )
    # --- A lowered phase-type leaf: rates rebuilt into a sub-generator ------
    phase_type = PhaseTypeDist(PhaseType([1.0, 0.0], [-2.0 2.0; 0.0 -2.0]), 1.0)
    phase_type_prob = InferenceAdapters.to_logdensity(
        _unknown(phase_type), _GAMMA_DATA
    )
    scen(
        _engine_target, [2.2, 1.3], (Constant(phase_type_prob),),
        "lowered phase-type engine logdensity (two phases)"
    )
    scen(
        _phase_type_logpdf, [2.2, 1.3],
        (Constant(phase_type.pt), Constant(1.7)),
        "lowered phase-type logpdf at 1.7 (two phases)"
    )
    scen(
        _phase_type_cdf, [2.2, 1.3],
        (Constant(phase_type.pt), Constant(1.7)),
        "lowered phase-type cdf at 1.7 (two phases)"
    )
    scen(
        _phase_type_cdf, [2.2, 1.3],
        (Constant(phase_type.pt), Constant(0.1)),
        "lowered phase-type cdf at 0.1 (two phases)"
    )
    truncated_prob = InferenceAdapters.to_logdensity(
        _unknown(truncated(Gamma(2.0, 1.5), 0.0, 8.0)), _GAMMA_DATA
    )
    scen(
        _engine_target, [2.2, 1.3], (Constant(truncated_prob),),
        "truncated leaf engine logdensity (truncated Gamma)"
    )

    # --- A censored leaf inside a ComposedDistributions tree ----------------
    censored_tree = compose(
        (
            a = uncertain(
                interval_censored(Gamma(2.0, 1.5), 1.0),
                :alpha => LogNormal(log(2.0), 0.2), :theta => LogNormal(
                    log(1.5), 0.2
                )
            ),
            b = LogNormal(0.8, 0.4),
        )
    )
    censored_tree_prob = InferenceAdapters.to_logdensity(
        censored_tree, _CENSORED_TREE_DATA
    )
    scen(
        _engine_target, [2.2, 1.3], (Constant(censored_tree_prob),),
        "engine logdensity (ComposedDistributions tree with a censored leaf)"
    )

    # --- uncertain(tree) with default priors --------------------------------
    default_tree = InferenceAdapters.to_logdensity(
        uncertain(compose((a = Gamma(2.0, 1.5), b = LogNormal(0.8, 0.4)))),
        _COMPOSED_DATA
    )
    scen(
        _engine_target, [2.2, 1.3, 0.7, 0.5], (Constant(default_tree),),
        "engine logdensity (uncertain tree, default priors)"
    )

    # --- A tree truncated on one event, scored per record -------------------
    truncated_tree = truncated(
        sequential(
            (
                infection_onset = uncertain(
                    Gamma(2.0, 1.5), :alpha => LogNormal(log(2.0), 0.2)
                ),
                onset_admit = LogNormal(0.5, 0.4),
            )
        );
        on = :admit
    )
    truncated_tree_prob = InferenceAdapters.to_logdensity(
        truncated_tree, _TRUNCATED_TREE_DATA
    )
    scen(
        _engine_target, [2.2], (Constant(truncated_tree_prob),),
        "engine logdensity (tree truncated on an event)"
    )

    # --- Records of the same delays on different dates, scored once ---------
    dated_prob = InferenceAdapters.to_logdensity(
        sequential(
            (
                infection_onset = uncertain(
                    Gamma(2.0, 1.5), :alpha => LogNormal(log(2.0), 0.2)
                ),
                onset_admit = LogNormal(0.5, 0.4),
            )
        ),
        [
            (infection = d, onset = d + 2, admit = d + 3, interval = 1)
                for d in (1, 15, 40)
        ]
    )
    scen(
        _engine_target, [2.2], (Constant(dated_prob),),
        "engine logdensity (dated records counted)"
    )

    # --- A bare uncertain leaf, with no tree around it ----------------------
    bare_leaf = InferenceAdapters.to_logdensity(
        uncertain(
            Gamma(2.0, 1.5), :alpha => LogNormal(log(2.0), 0.2),
            :theta => LogNormal(log(1.5), 0.2)
        ),
        _GAMMA_DATA
    )
    scen(
        _engine_target, [2.2, 1.3], (Constant(bare_leaf),),
        "engine logdensity (bare uncertain leaf)"
    )

    return out
end

# Event trees with one estimated mean, each with a record. Fitted through both
# Turing and Wren.
function event_trees()
    onset_admit = uncertain(LogNormal(1.0, 0.5), :mu => Normal(1.0, 0.3))
    outcome = resolve(
        (death = LogNormal(0.5, 0.4), discharge = Gamma(2.0, 1.0));
        share = (; death = 0.3)
    )
    return (
        (
            "one step", sequential(:onset_admit => onset_admit),
            (onset = 0.0, admit = 2.0),
        ),
        (
            "a split",
            sequential(:onset_admit => onset_admit, :outcome => outcome),
            (onset = 0.0, admit = 2.0, death = 4.0, discharge = missing),
        ),
    )
end

# The `DynamicPPL` extension's turing model. It is its own category because
# DynamicPPL itself needs runtime activity under Enzyme: the store happens in
# `DynamicPPL._evaluate!!` (the model is stored into the evaluation state) and a
# plain `@model` with `LogDensityFunction(model; adtype = AutoEnzyme(mode =
# Enzyme.Forward))` fails the same way, so nothing in this package causes it.
# The Enzyme entries for this category use `EpiAwareADTools`'s shared
# `dynamicppl_runtime_activity` mode; every other scenario runs on the strict
# Enzyme entries.
function _dynamicppl_scenarios(; with_reference::Bool)
    out = DIT.Scenario{:gradient, :out}[]
    turing_ldf = DynamicPPL.LogDensityFunction(
        InferenceAdapters.to_turing(
            GammaShapeScaleFit(2.0, 1.5), _GAMMA_DATA
        )
    )
    push!(
        out,
        _scenario(
            _turing_target, [2.2, 1.3], (Constant(turing_ldf),),
            "to_turing model logdensity " *
                "(Gamma shape and scale estimated)";
            with_reference = with_reference
        )
    )
    for (label, tree, record) in event_trees()
        tree_ldf = DynamicPPL.LogDensityFunction(
            InferenceAdapters.to_turing(tree, [record])
        )
        push!(
            out,
            _scenario(
                _turing_target, [1.1], (Constant(tree_ldf),),
                "to_turing model logdensity (event tree with $label)";
                with_reference = with_reference
            )
        )
    end
    for (label, slopes) in slopes_fits()
        slopes_ldf = DynamicPPL.LogDensityFunction(
            InferenceAdapters.to_turing(
                slopes, _NORMAL_DATA; loglik = _slopes_loglik
            ), DynamicPPL.getlogjoint_internal, DynamicPPL.LinkAll()
        )
        push!(
            out,
            _scenario(
                _turing_target, [0.3, -0.2, 0.5, 0.2], (Constant(slopes_ldf),),
                "to_turing unconstrained ($label)";
                with_reference = with_reference
            )
        )
    end
    named_ldf = DynamicPPL.LogDensityFunction(
        InferenceAdapters.to_turing(
            named_model(), _named_data(); loglik = _named_loglik
        ), DynamicPPL.getlogjoint_internal, DynamicPPL.LinkAll()
    )
    push!(
        out,
        _scenario(
            _turing_target, [0.5, 0.3, -0.2, 0.5, 0.2, 0.1],
            (Constant(named_ldf),), "to_turing unconstrained (priors by name)";
            with_reference = with_reference
        )
    )
    # A larger model that uses the law the fit returns.
    counts_ldf = DynamicPPL.LogDensityFunction(
        _counts_model(
            InferenceAdapters.to_turing(_unknown(Gamma(2.0, 1.5)), _GAMMA_DATA),
            [1.0, 2.0, 4.0], [4, 9, 16]
        )
    )
    push!(
        out,
        _scenario(
            _turing_target, [2.2, 1.3], (Constant(counts_ldf),),
            "to_turing law used in a larger model";
            with_reference = with_reference
        )
    )
    effects, tree, counts, records = part_data()
    parts_ldf = DynamicPPL.LogDensityFunction(
        _parts_model(
            InferenceAdapters.to_turing(effects),
            InferenceAdapters.to_turing(tree), counts, records
        )
    )
    push!(
        out,
        _scenario(
            _turing_target, [0.3, -0.2, 0.7, 2.0, 1.1, 0.4, 0.8, 0.6],
            (Constant(parts_ldf),), "to_turing parts of a larger model";
            with_reference = with_reference
        )
    )
    many = ManyNumbers(40)
    many_ldf = DynamicPPL.LogDensityFunction(
        _many_model(InferenceAdapters.to_turing(many))
    )
    push!(
        out,
        _scenario(
            _turing_target, collect(0.05 .* (1:40)), (Constant(many_ldf),),
            "to_turing part of forty numbers"; with_reference = with_reference
        )
    )
    series_ldf = DynamicPPL.LogDensityFunction(
        InferenceAdapters.to_turing(
            Series(fill(2.0, 5)), [1.0, 2.0, 3.0, 2.0, 1.0];
            loglik = _series_loglik
        )
    )
    push!(
        out,
        _scenario(
            _turing_target, [0.8, 1.9, 2.7, 2.2, 1.1], (Constant(series_ldf),),
            "to_turing array with no prior, scored in a loop";
            with_reference = with_reference
        )
    )
    return out
end

# An object with many single numbers. Julia gives up on the types of a recursion
# over more than 32 of them.
struct ManyNumbers
    n::Int
end
InferenceAdapters.parameter_rows(d::ManyNumbers) = [
    (
        name = Symbol(:b, i), value = 0.1i, prior = Normal(0.0, 1.0 + i % 2),
        support = (-Inf, Inf),
    ) for i in 1:d.n
]
InferenceAdapters.reconstruct_rows(::ManyNumbers, x::AbstractVector) = x
score_many(values) = sum(i -> logpdf(Normal(0.1i, 1.0), values[i]), 1:40)

DynamicPPL.@model function _many_model(part)
    many ~ DynamicPPL.to_submodel(part)
    DynamicPPL.@addlogprob! score_many(many)
    return nothing
end

# Two objects for a larger model, with counts and event times it scores: fitted
# values from an array of parameters, as a formula gives, and an event tree.
function part_data()
    delay = uncertain(sequential(:a => Gamma(2.0, 1.0), :b => LogNormal()))
    return (
        Effects([1.0 0.0; 0.0 1.0; 1.0 1.0]), delay, [2, 1, 4],
        [[1.0, 2.5], [0.4, 1.2]],
    )
end

DynamicPPL.@model function _parts_model(effects, tree, counts, records)
    effect ~ DynamicPPL.to_submodel(effects)
    delay ~ DynamicPPL.to_submodel(tree)
    share ~ Beta(2.0, 2.0)
    DynamicPPL.@addlogprob! score_parts(effect, delay, share, counts, records)
    return nothing
end

# What a larger model adds for `part_data`, beside the priors.
function score_parts(rate, law, share, counts, records)
    total = sum(eachindex(counts)) do i
        logpdf(Poisson(share * rate[i]), counts[i])
    end
    for record in records
        total += logpdf(law, record)
    end
    return total
end

struct Effects
    x::Matrix{Float64}
end
InferenceAdapters.parameter_rows(::Effects) = [
    (
        name = Symbol("place.z"), value = [0.1, 0.2],
        prior = product_distribution([Normal(), Normal()]),
        support = (-Inf, Inf),
    ),
    (
        name = Symbol("place.σ"), value = 0.5, prior = Exponential(1.0),
        support = (0.0, Inf),
    ),
]
function InferenceAdapters.reconstruct_rows(
        effects::Effects, x::AbstractVector
    )
    return map(eachrow(effects.x)) do row
        exp(x[3] * (row[1] * x[1] + row[2] * x[2]))
    end
end

DynamicPPL.@model function _counts_model(fit, days, counts)
    law ~ DynamicPPL.to_submodel(fit, false)
    for (day, count) in zip(days, counts)
        DynamicPPL.@addlogprob! logpdf(Poisson(day * mean(law)), count)
    end
    return law
end

# Convolutions with no closed form are integrated numerically, so a backend's
# gradient carries quadrature noise (about 1e-7 relative) against the
# ForwardDiff reference. They are their own category, run with a looser
# tolerance (`rtol = 1e-6`) in `test/ad/scenarios.jl`, so the analytic scenarios
# above keep their machine-precision comparison. Each is a convolution a
# generation-time or serial-interval fit builds.
function _quadrature_scenarios(; with_reference::Bool)
    out = DIT.Scenario{:gradient, :out}[]
    scen(f, θ, contexts, name) = push!(
        out,
        _scenario(f, θ, contexts, name; with_reference = with_reference)
    )
    gamma_lognormal = InferenceAdapters.to_logdensity(
        _unknown(convolved(Gamma(2.0, 1.5), LogNormal(0.5, 0.4))), _GAMMA_DATA
    )
    scen(
        _engine_target, [2.2, 1.3, 0.4, 0.5], (Constant(gamma_lognormal),),
        "convolved engine logdensity (Gamma + LogNormal, numerical)"
    )
    gamma_exponential = InferenceAdapters.to_logdensity(
        _unknown(convolved(Gamma(2.0, 1.5), Exponential(1.2))), _GAMMA_DATA
    )
    scen(
        _engine_target, [2.2, 1.3, 1.1], (Constant(gamma_exponential),),
        "convolved engine logdensity (Gamma + Exponential, numerical)"
    )
    return out
end

@doc raw"""
    backends()

The AD backends to test, as `(; name, backend)` named tuples. One entry per
testitem in `test/ad/scenarios.jl`.
"""
function backends()
    return [
        (name = "ForwardDiff", backend = AutoForwardDiff()),
        (
            name = "ReverseDiff (tape)",
            backend = AutoReverseDiff(compile = false),
        ),
        (
            name = "ReverseDiff (compiled)",
            backend = AutoReverseDiff(compile = true),
        ),
        (
            name = "Enzyme forward",
            backend = AutoEnzyme(mode = Enzyme.Forward),
        ),
        (
            name = "Enzyme reverse",
            backend = AutoEnzyme(mode = Enzyme.Reverse),
        ),
        (
            name = "Enzyme forward (runtime activity)",
            backend = AutoEnzyme(
                mode = EpiAwareADTools.dynamicppl_runtime_activity(
                    Enzyme.Forward
                )
            ),
        ),
        (
            name = "Enzyme reverse (runtime activity)",
            backend = AutoEnzyme(
                mode = EpiAwareADTools.dynamicppl_runtime_activity(
                    Enzyme.Reverse
                )
            ),
        ),
        (name = "Mooncake reverse", backend = AutoMooncake(config = nothing)),
        (name = "Mooncake forward", backend = AutoMooncakeForward()),
    ]
end

"Points to replay a compiled tape at, for a scenario that needs its own."
function replay_points()
    # The default points reach a law with less than 1e-13 of its mass below the
    # bound, where Distributions works out the `cdf` in another way.
    return Dict(
        "built-in rows unconstrained logdensity (truncated InverseGaussian)" =>
            [
            [2.1, 1.3], [3.7, 2.9], [1.3, 0.5], [5.0, 4.2], [0.0, -0.8],
            [7.5, 5.1], [4.0, 1.7], [1.0, 1.7], [2.5, 3.2], [2.5, 0.2],
        ]
    )
end

"Scenario names broken on every backend."
broken_scenario_names() = String[]

"Per-backend broken scenario names (`Dict{String, Set{String}}`)."
backend_broken_scenarios() = Dict{String, Set{String}}()

"Per-backend scenario names too unstable to run at all."
backend_skip_scenarios() = Dict{String, Set{String}}()

@doc """
Scenario names the docs benchmark page times: one per codec family.
Preparing every backend's rule for the whole suite takes longer than the docs
build allows, and the suite itself is what the per-backend CI covers.
"""
function benchmark_scenario_names()
    return [
        "engine logdensity (Gamma shape and scale estimated)",
        "built-in rows engine logdensity (Weibull)",
        "unconstrained wrapper logdensity (Gamma shape and scale)",
        "engine logdensity (ComposedDistributions tree)",
        "censored leaf engine logdensity (interval-censored Gamma)",
        "censored leaf engine logdensity (100 daily records)",
        "modified leaf engine logdensity (affine Gamma)",
        "convolved engine logdensity (Normal + Normal)",
        "compound engine logdensity (cluster sizes, counted)",
        "engine logdensity (reparameterised negative binomial)",
    ]
end

end # module ADFixtures

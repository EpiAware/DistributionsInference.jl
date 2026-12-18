# The public API surface: `export` for the names a caller writes, `public`
# (Julia 1.11+) for the ones a caller implements or that a package loaded
# alongside this one already owns.

# The fit protocol. A fittable object implements `parameter_rows` and
# `reconstruct`; the rest is generic on top of them. `parameter_rows` is
# exported because a caller reads it to see what a distribution declares;
# `reconstruct` and `flat_dimension` are the engine's side of the protocol, so
# they stay `public`.
export parameter_rows
public estimated_rows, flat_dimension, reconstruct,
    extra_logprior, extra_prior_state

# Default-prior assembly over the protocol. `default_prior` is the per-row
# hook `with_priors` calls, and `ComposedDistributions` exports a function of
# that name, so exporting it here would make `using DistributionsInference,
# ComposedDistributions` ambiguous on first use.
export with_priors
public default_prior, WithPriors

# A negative binomial in its mean and dispersion, fittable as it stands
# (`src/negbin.jl`). Exported because a caller writes `NegBin(R, k)`; a package
# with its own `NegBin` imports this one instead of defining a second.
export NegBin

# The PPL-neutral log-density engine. `logdensity` stays unexported: it is a
# second spelling of `LogDensityProblems.logdensity`, which `FitLogDensity`
# implements already, and a session with either `LogDensityProblems` or
# `Turing` in it owns that name too. `template`/`observations`/`flat_priors`
# are the accessors an engine author reaches for instead of a `FitLogDensity`
# struct field directly. `distribution_to_logdensity(...; unconstrained = true)`
# returns an `UnconstrainedLogDensity`, which wraps a `FitLogDensity`.
# `dist_to_logdensity` is an alias, documented as such with the full name
# canonical.
export distribution_to_logdensity, dist_to_logdensity
public FitLogDensity, UnconstrainedLogDensity, logdensity, template,
    observations, flat_priors

# `draws_to_chain` keys raw sampler draws (a `dim x niter` matrix, or a
# vector of `dim`-length vectors) into a dotted-name `FlexiChain`
# (`FlexiChains` is a hard dependency; implemented directly in
# `readback.jl`). Public because an engine whose sampler hands back raw draws
# rather than a chain of its own needs it to build one; it stays `public`
# rather than exported since it is a sampler-author tool, not an everyday
# call.
public draws_to_chain

# The posterior-output API, and the only way this package reads a chain (or
# raw draws) back onto a fitted object. `inference_to_distribution` is one
# verb with three results: the equal-weight `MixtureModel` over the draws (no
# reduction), the plug-in point estimate (a reduction positional), and the
# vector of every draw (`each = true`). It also dispatches on a `VarName`-keyed
# chain once `DynamicPPL` or `Wren` is loaded alongside this package.
# `inference_to_dist` is an alias, documented as such with the full name
# canonical.
export inference_to_distribution, inference_to_dist

# The raw-draws access verb: `inference_to_parameters` is an everyday call a
# caller writes directly (the parameter draws themselves, e.g. to build a
# `DataFrame`). `inference_to_parameter_distribution` is exported for the same
# reason: a caller reaches for it directly for a joint-posterior Gaussian
# approximation (e.g. Markov melding), even though its only method lives
# behind the `Bijectors` extension.
export inference_to_parameters, inference_to_parameter_distribution

# DynamicPPL and Wren models over a fittable object's estimated parameters.
# Stubs here (docstrings in `turing.jl` and `wren.jl`); each returns the model
# only, and the method lives in `DistributionsInferenceDynamicPPLExt` or
# `DistributionsInferenceWrenExt`. A caller samples with the PPL's own tools.
# `dist_to_turing` and `dist_to_wren` are aliases.
export distribution_to_turing, dist_to_turing
export distribution_to_wren, dist_to_wren

# The unconstrained <-> constrained transform and the objective round trip
# built on it. Stubs here (docstrings in `bijectors.jl`); every method lives in
# `DistributionsInferenceBijectorsExt`. Both transforms are what an engine
# author calls rather than fitting entry points, so they stay unexported, while
# the two ends of the objective round trip a caller writes are exported.
export logdensity_to_objective, objective_to_distribution
public to_constrained, to_unconstrained

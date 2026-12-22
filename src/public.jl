# The public API surface: `export` for what a caller writes to declare a model,
# `public` for the names that convert to and from another package's form. Those
# are short and general, so a caller imports each one by name, as in
# `using DistributionsInference: to_turing, from_inference`.

# The fit protocol. A fittable object implements `parameter_rows` and
# `reconstruct_rows`; the rest is generic on top of them. `parameter_rows` is
# exported because a caller reads it to see what a distribution declares;
# `reconstruct_rows` and `flat_dimension` are the engine's side of the protocol,
# so they stay `public`.
export parameter_rows
public estimated_rows, flat_dimension, reconstruct_rows,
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

# A model or log density to sample or optimise, and the result read back.
# `logdensity` is a second spelling of `LogDensityProblems.logdensity`.
# `template`, `observations` and `flat_priors` read a `FitLogDensity`.
public to_logdensity, to_turing, to_wren, from_inference
public FitLogDensity, UnconstrainedLogDensity, logdensity, template,
    observations, flat_priors

# Raw sampler draws keyed into a dotted-name `FlexiChain`.
public draws_to_chain

# The parameter draws themselves, and a Gaussian fitted to them.
export inference_to_parameters, inference_to_parameter_distribution

# The unconstrained transform, and the objective built on it.
export logdensity_to_objective
public to_constrained, to_unconstrained

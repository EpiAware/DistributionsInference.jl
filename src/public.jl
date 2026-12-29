# The public API surface: `export` for what a caller writes to declare a model,
# `public` for the names that convert to and from another package's form. Those
# are short and general, so a caller imports each one by name, as in
# `using InferenceAdapters: to_turing, from_inference`.

# The fit protocol. A fittable object implements `parameter_rows` and
# `reconstruct_rows`; the rest is generic on top of them. `parameter_rows` is
# exported because a caller reads it to see what a distribution declares;
# `reconstruct_rows` is the engine's side of the protocol, so it stays `public`.
export parameter_rows
public estimated_rows, reconstruct_rows,
    extra_logprior, extra_prior_state, default_loglik, model_priors

# Default-prior assembly over the protocol. `default_prior` is the per-row
# hook `with_priors` calls, and `ComposedDistributions` exports a function of
# that name, so exporting it here would make `using InferenceAdapters,
# ComposedDistributions` ambiguous on first use.
export with_priors
public default_prior, WithPriors, ParameterDistribution, parameter_names

# Priors by name, and what a package adds for a type of its own.
public uncertain, var"@uncertain", priors, Uncertain, Priors
public named_rows, with_named_rows, value_paths, path_hint, Level, Cell

# What makes a law of a type of your own fittable as it stands.
public param_names, param_supports

# The limits of the values of a vector prior of your own.
public prior_limits

# A model or log density to sample or optimise, and the result read back.
# `logdensity` is a second spelling of `LogDensityProblems.logdensity`.
# `template`, `observations` and `flat_priors` read a `FitLogDensity`.
public to_logdensity, to_turing, to_wren, from_inference
public FitLogDensity, UnconstrainedLogDensity, logdensity, template,
    observations, flat_priors

# Raw sampler draws keyed into a dotted-name `FlexiChain`.
public to_chain

# The parameter draws themselves, as an object reports them, and a law fitted to
# them that can be the prior of another fit.
public to_parameters, reported_parameters, to_parameter_distribution

# The unconstrained transform.
public to_constrained, to_unconstrained

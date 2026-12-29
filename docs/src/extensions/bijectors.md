# [Bijectors extension](@id extension-bijectors)

`InferenceAdaptersBijectorsExt` is loaded automatically when Bijectors is available alongside InferenceAdapters.
It supplies the bijector for each prior.
The fit then runs on an unconstrained flat vector through [`to_unconstrained`](@ref InferenceAdapters.to_unconstrained) and [`to_constrained`](@ref InferenceAdapters.to_constrained).

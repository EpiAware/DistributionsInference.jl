# Bijectors extension

`InferenceAdaptersBijectorsExt` is loaded automatically when Bijectors is available alongside InferenceAdapters. It supplies the bijector for each prior. The fit then runs on an unconstrained flat vector through [`to_unconstrained`](/lib/public#InferenceAdapters.to_unconstrained) and [`to_constrained`](/lib/public#InferenceAdapters.to_constrained).

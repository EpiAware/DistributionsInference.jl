# [ComposedDistributions extension](@id extension-composed-distributions)

`InferenceAdaptersComposedDistributionsExt` is loaded automatically when ComposedDistributions is available alongside InferenceAdapters.
It makes a tree of delays fittable.
[`@uncertain`](@ref InferenceAdapters.@uncertain) names a parameter by its place in the tree, as in `onset_admit.alpha`.
A shared delay goes by its tag or by any of its places, and the probabilities of a `resolve` are one entry, `branch_probs`.
A fitted result is a tree of the same shape.
A pool adds the parameters of its population and those of each member.

See [Fitting a composed distribution](@ref composed-distributions) for an example.

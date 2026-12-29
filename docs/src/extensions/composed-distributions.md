# [ComposedDistributions extension](@id extension-composed-distributions)

`InferenceAdaptersComposedDistributionsExt` is loaded automatically when ComposedDistributions is available alongside InferenceAdapters.
It makes a tree of delays fittable.
The parameters marked with `uncertain` are estimated, and a fitted result is a tree of the same shape.
A pool adds the parameters of its population and those of each member.

See [Fitting a composed distribution](@ref composed-distributions) for an example.

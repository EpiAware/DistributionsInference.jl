# [Mooncake extension](@id extension-mooncake)

`InferenceAdaptersMooncakeExt` is loaded automatically when Mooncake is available alongside InferenceAdapters.
A fitting problem keeps the names of its parameters to read results back.
The extension tells Mooncake that these have no derivative, so that a gradient does not spend time on them.

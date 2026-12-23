# [ReverseDiff extension](@id extension-reverse-diff)

`DistributionsInferenceReverseDiffExt` is loaded automatically when ReverseDiff is available alongside DistributionsInference.
It checks a compiled tape each time the tape is used at a new point.
A point that scores `-Inf`, such as a value outside a parameter's range or data outside the support of the law, gives `-Inf` and a zero gradient, wherever the tape was recorded.
A tape whose log density is wrong at the new point is refused with an error.
This happens when a likelihood of your own takes a different branch there.

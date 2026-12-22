# [ReverseDiff extension](@id extension-reverse-diff)

`DistributionsInferenceReverseDiffExt` is loaded automatically when ReverseDiff is available alongside DistributionsInference.
It makes a compiled tape correct at points other than the one it was recorded at.
A value outside a parameter's range scores `-Inf` with a zero gradient, whichever side of the range the tape was recorded on.

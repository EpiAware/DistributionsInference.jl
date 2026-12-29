# InferenceAdapters x Accessors: `@set priors(x).place.σ = law`.
module InferenceAdaptersAccessorsExt

using Accessors: Accessors, IndexLens, PropertyLens
using InferenceAdapters: Priors, priors, uncertain, _changed, _changes_of

Accessors.set(x, ::typeof(priors), p::Priors) = uncertain(x, _changes_of(p)...)
Accessors.set(p::Priors, ::PropertyLens{name}, y) where {name} =
    _changed(p, name, y)
Accessors.set(p::Priors, at::IndexLens, y) = _changed(p, only(at.indices), y)

end # module

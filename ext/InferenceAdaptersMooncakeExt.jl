# InferenceAdapters x Mooncake: what a problem keeps for reading its results has
# no derivative, so a gradient does not go through it.
module InferenceAdaptersMooncakeExt

using InferenceAdapters: _Aside
using Mooncake: Mooncake, NoTangent

Mooncake.tangent_type(::Type{<:_Aside}) = NoTangent

end # module

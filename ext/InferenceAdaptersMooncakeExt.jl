# InferenceAdapters x Mooncake: what a problem keeps for reading its results has
# no derivative, so a gradient does not go through it.
module InferenceAdaptersMooncakeExt

using InferenceAdapters: _Aside, _has_own_method, _has_own_rows
using Mooncake: Mooncake, NoTangent

Mooncake.tangent_type(::Type{<:_Aside}) = NoTangent

# Asking which methods a type has does not depend on its numbers.
Mooncake.@zero_derivative(
    Mooncake.DefaultCtx, Tuple{typeof(_has_own_method), Vararg}
)
Mooncake.@zero_derivative Mooncake.DefaultCtx Tuple{typeof(_has_own_rows), Any}

end # module

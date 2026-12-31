# Accessors extension

`InferenceAdaptersAccessorsExt` is loaded automatically when Accessors is available alongside InferenceAdapters. It lets `@set` change one prior or known value in the list that [`priors`](/lib/public#InferenceAdapters.priors) gives. The result is a copy of the object, as with [`uncertain`](/lib/public#InferenceAdapters.uncertain).

```julia
using InferenceAdapters, Distributions, Accessors
using InferenceAdapters: @uncertain, priors

delay = @uncertain Gamma(alpha ~ LogNormal(0.7, 0.2), theta = 1.0)
known = @set priors(delay).alpha = 2.0
priors(known)
```

```ansi
alpha = 2.0
theta = 1.0
```

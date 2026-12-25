# Draws the figure in the README: a Gamma fitted to simulated data by
# maximum a posteriori, from the repository root with
#
#   julia --project=docs docs/readme_figure.jl
using DistributionsInference, Distributions, Random
using DistributionsInference: from_inference, to_logdensity
using Bijectors, Optim, LogDensityProblems
using CairoMakie

template = Gamma(2.0, 1.0)
data = rand(Xoshiro(1), Gamma(3.0, 1.5), 200)

prob = to_logdensity(template, data; unconstrained = true)
result = Optim.optimize(
    z -> -LogDensityProblems.logdensity(prob, z),
    DistributionsInference.to_unconstrained(prob), LBFGS()
)
fitted = from_inference(prob, Optim.minimizer(result))

fig = Figure(size = (640, 360))
ax = Axis(fig[1, 1]; xlabel = "x", ylabel = "density")
hist!(ax, data; normalization = :pdf, bins = 24, color = (:grey, 0.5))
xs = range(0, maximum(data); length = 200)
label = "fitted $(round.(params(fitted); digits = 2))"
lines!(ax, xs, pdf.(fitted, xs); linewidth = 3, label = label)
lines!(ax, xs, pdf.(Gamma(3.0, 1.5), xs); linestyle = :dash, label = "truth")
axislegend(ax)
save(joinpath(@__DIR__, "src", "assets", "readme-fit.svg"), fig)
println(fitted)

# Draws the figure in the README: a Gamma fitted to simulated delays and a
# growth curve fitted to simulated daily cases, from the repository root with
#
#   julia --project=docs docs/readme_figure.jl
using InferenceAdapters, Distributions, Random
using CairoMakie

# The models, the data and the fits are those of the README.
readme = read(joinpath(@__DIR__, "..", "README.md"), String)
for block in eachmatch(r"```julia\n(.*?)```"s, readme)
    include_string(@__MODULE__, block[1])
end

fig = Figure(size = (900, 340))
ax = Axis(fig[1, 1]; xlabel = "Delay (days)", ylabel = "Density")
hist!(ax, delays; normalization = :pdf, bins = 24, color = (:grey, 0.5))
xs = range(0, maximum(delays); length = 200)
lines!(ax, xs, pdf.(delay, xs); linewidth = 3, label = "fitted")
lines!(ax, xs, pdf.(Gamma(3.0, 1.5), xs); linestyle = :dash, label = "truth")
axislegend(ax)

days = eachindex(cases)
ax = Axis(fig[1, 2]; xlabel = "Day", ylabel = "Cases")
scatter!(ax, days, cases; color = (:grey, 0.8))
lines!(ax, days, expected(growth, days); linewidth = 3, label = "fitted")
lines!(
    ax, days, expected(Growth(5.0, 0.1), days);
    linestyle = :dash, label = "truth"
)
axislegend(ax; position = :lt)
save(joinpath(@__DIR__, "src", "assets", "readme-fit.svg"), fig)
println((delay, growth))

# Draws the figure in the README: a Gamma fitted to simulated delays and a
# pathway of two delays fitted to simulated patients, from the repository root
# with
#
#   julia --project=docs docs/readme_figure.jl
using InferenceAdapters, Distributions, Random
using CairoMakie

# The models, the data and the fits are those of the README.
readme = read(joinpath(@__DIR__, "..", "README.md"), String)
for block in eachmatch(r"```julia\n(.*?)```"s, readme)
    include_string(@__MODULE__, block[1])
end

function panel!(position, title, data, law, truth)
    ax = Axis(position; title, xlabel = "Days", ylabel = "Density")
    hist!(ax, data; normalization = :pdf, bins = 20, color = (:grey, 0.5))
    xs = range(0, maximum(data); length = 200)
    lines!(ax, xs, pdf.(law, xs); linewidth = 3, label = "fitted")
    lines!(ax, xs, pdf.(truth, xs); linestyle = :dash, label = "truth")
    return ax
end

fig = Figure(size = (960, 320))
ax = panel!(fig[1, 1], "A delay", delays, fitted_delay, Gamma(3.0, 1.5))
axislegend(ax)
for (i, name) in enumerate((:onset_admit, :onset_report))
    title = "Pathway: " * replace(string(name), "_" => " to ")
    data = [patient[name] for patient in patients]
    panel!(fig[1, i + 1], title, data, event(fitted, name), event(truth, name))
end
save(joinpath(@__DIR__, "src", "assets", "readme-fit.svg"), fig)
println((fitted_delay, fitted))

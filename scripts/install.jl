# From the consumer project, run `julia --project=. WarmupHMC.jl/scripts/install.jl`.
using Pkg, TOML
include("source_specs.jl")

root = dirname(@__DIR__)
project = TOML.parsefile(joinpath(root, "Project.toml"))
specs = git_source_specs(project["sources"])
revision = readchomp(`git -C $root rev-parse HEAD`)
push!(specs, PackageSpec(; url="https://github.com/nsiccha/WarmupHMC.jl", rev=revision))
Pkg.add(specs)

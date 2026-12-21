@testitem "Installer preserves Git sources" default_imports=false begin
    using Test, TOML
    root = dirname(@__DIR__)
    include(joinpath(root, "scripts", "source_specs.jl"))
    sources = TOML.parsefile(joinpath(root, "Project.toml"))["sources"]

    # Check the inputs to Pkg.add without fetching packages or changing the test project.
    specs = git_source_specs(sources)
    @test sort([spec.name for spec in specs]) == sort(collect(keys(sources)))
    for spec in specs
        source = sources[spec.name]
        @test spec.url == source["url"]
        @test spec.rev == source["rev"]
        @test spec.subdir == get(source, "subdir", nothing)
    end
    # In particular, the two Optimization packages share a URL and revision.
    @test allunique((spec.url, spec.rev, spec.subdir) for spec in specs)
end

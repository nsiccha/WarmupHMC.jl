@testitem "Enzyme dogfood sources" begin
    using Test, TOML

    # Every environment in this repository that runs WarmupHMC's own Enzyme
    # gradients pins Enzyme's `dogfood` line: the package tests, the web tests and
    # the dashboard app. They must pin ONE commit, with EnzymeCore from that same
    # commit's `lib/EnzymeCore` (enzyme-use, "The dogfood line": a different
    # EnzymeCore lacks the fork's API), and list `Enzyme_jll` in [extras] so that
    # the native build that commit declares, written as `Enzyme_jll` preferences
    # by the fleet resolver or the public installer, takes effect.
    #
    # `.github/scripts/instantiate.jl` relies on the pair too: in its CI modes it
    # develops both packages from one clone, or replaces both with the registered
    # release, and refuses a pair that does not come from one commit. Those modes
    # (`WARMUPHMC_ENZYME` set) rewrite the two sources of the environment they set
    # up for the rest of the job, so there the committed file is the one checked.

    root = pkgdir(WarmupHMC)
    function pinned_project(environment)
        isempty(get(ENV, "WARMUPHMC_ENZYME", "")) &&
            return TOML.parsefile(joinpath(root, environment, "Project.toml"))
        TOML.parse(read(`git -C $root show HEAD:$environment/Project.toml`, String))
    end
    environments = ["test", "web/src/test", "web/app"]
    pins = map(environments) do environment
        project = pinned_project(environment)
        sources = get(project, "sources", Dict())
        enzyme = get(sources, "Enzyme", nothing)
        core = get(sources, "EnzymeCore", nothing)
        @testset "$environment" begin
            @test haskey(project["deps"], "Enzyme")
            @test haskey(project["deps"], "EnzymeCore")
            @test haskey(get(project, "extras", Dict()), "Enzyme_jll")
            @test enzyme !== nothing
            @test core !== nothing
            if enzyme !== nothing && core !== nothing
                @test enzyme["url"] == "https://github.com/nsiccha/Enzyme.jl"
                @test occursin(r"^[0-9a-f]{40}$", enzyme["rev"])
                @test !haskey(enzyme, "subdir")
                @test core == Dict("url" => enzyme["url"], "rev" => enzyme["rev"],
                                   "subdir" => "lib/EnzymeCore")
            end
        end
        enzyme === nothing ? nothing : enzyme["rev"]
    end
    @test length(unique(pins)) == 1
end

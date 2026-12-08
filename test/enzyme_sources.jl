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
    # up for the rest of the job, so there the committed files are the ones checked.
    #
    # The dashboard runs from its committed Manifests (`web/`, `web/app/`, written
    # by the fleet's `pin-deps.sh`), not from its [sources], so those must record
    # the same commit as well. `pin-deps.sh` spells the repository URL with `.git`;
    # the check compares repositories, not spellings.

    root = pkgdir(WarmupHMC)
    function committed(path)
        isempty(get(ENV, "WARMUPHMC_ENZYME", "")) &&
            return TOML.parsefile(joinpath(root, path))
        TOML.parse(read(`git -C $root show HEAD:$path`, String))
    end
    repository(url) = replace(url, r"\.git$" => "")
    environments = ["test", "web/src/test", "web/app"]
    pins = map(environments) do environment
        project = committed("$environment/Project.toml")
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
                @test repository(enzyme["url"]) == "https://github.com/nsiccha/Enzyme.jl"
                @test occursin(r"^[0-9a-f]{40}$", enzyme["rev"])
                @test !haskey(enzyme, "subdir")
                @test core == Dict("url" => enzyme["url"], "rev" => enzyme["rev"],
                                   "subdir" => "lib/EnzymeCore")
            end
        end
        enzyme === nothing ? nothing : (repository(enzyme["url"]), enzyme["rev"])
    end
    @test length(unique(pins)) == 1

    pin = first(pins)
    for environment in ["web", "web/app"]
        @testset "$environment/Manifest.toml" begin
            deps = committed("$environment/Manifest.toml")["deps"]
            enzyme = only(deps["Enzyme"])
            core = only(deps["EnzymeCore"])
            @test haskey(deps, "Enzyme_jll")
            @test pin !== nothing
            if pin !== nothing
                @test (repository(get(enzyme, "repo-url", "")), get(enzyme, "repo-rev", "")) == pin
                @test (repository(get(core, "repo-url", "")), get(core, "repo-rev", "")) == pin
            end
            @test !haskey(enzyme, "repo-subdir")
            @test get(core, "repo-subdir", "") == "lib/EnzymeCore"
        end
    end
end

# Shared setup for package, web-test, docs and research CI environments.
# Julia 1.10 ignores [sources]. Develop WarmupHMC and its maintained sources
# together on every supported version.
#
# Environments that pin Enzyme's `dogfood` line declare Enzyme and EnzymeCore
# from one commit in their [sources]. `WARMUPHMC_ENZYME` selects how this script
# provides that pair:
#
#   (unset)      like every other maintained source: Git entries at the pinned
#                commit. On a fleet host the KB resolver or the `julia` front then
#                loads the libEnzyme build the commit declares.
#   `public`     hosted CI on Linux x86_64 with Julia 1.10 or 1.13: develop both
#                packages from ONE clone of the pinned commit, install that
#                commit's public native build with Enzyme.jl's own
#                `deps/dogfood-libenzyme/install.jl` and run its provenance
#                canaries. The installer refuses any other platform; it never
#                falls back to the stock library.
#   `registered` hosted CI rows with no public build of the dogfood library
#                (Windows, macOS, the Julia prerelease): resolve the registered
#                Enzyme release and its own library instead (decision `018vwpu`).
#
# The two CI modes rewrite this environment's two Enzyme source entries for the
# rest of the job (paths to the clone, or none), so that Pkg keeps what was
# resolved; the tracked file is unchanged otherwise. Use them on a disposable
# checkout only.
using Pkg, TOML

const root = normpath(joinpath(@__DIR__, "../.."))
const project_file = Base.active_project()
project_file === nothing && error("Run with --project=<environment>")
const original_project = read(project_file, String)
const project = TOML.parse(original_project)
const sources = TOML.parsefile(joinpath(root, "Project.toml"))["sources"]
for (name, source) in get(project, "sources", Dict())
    haskey(source, "url") || continue
    if haskey(sources, name) && sources[name] != source
        error("$name source differs from the root Project.toml")
    end
    sources[name] = source
end

const enzyme_mode = get(ENV, "WARMUPHMC_ENZYME", "")
enzyme_mode in ("", "public", "registered") ||
    error("WARMUPHMC_ENZYME must be unset, `public` or `registered`, not `$enzyme_mode`")
const enzyme_source = get(sources, "Enzyme", nothing)
enzyme_mode == "" || enzyme_source !== nothing ||
    error("WARMUPHMC_ENZYME=$enzyme_mode, but $(project_file) pins no Enzyme source")

# Keep clones outside TestItemRunner's repository scan. Reuse the runner's
# temporary directory across steps; locally, retain a private temporary folder
# because the resolved Manifest must still find its paths after this exits.
const dependency_dir = haskey(ENV, "RUNNER_TEMP") ?
    joinpath(ENV["RUNNER_TEMP"], "WarmupHMC-dependencies") : mktempdir(; cleanup=false)
mkpath(dependency_dir)

function clone(name, source)
    path = joinpath(dependency_dir, name)
    if !isdir(path)
        run(`git clone --filter=blob:none --no-checkout $(source["url"]) $path`)
    end
    run(`git -C $path fetch --depth=1 origin $(source["rev"])`)
    run(`git -C $path checkout --detach FETCH_HEAD`)
    return path
end
checkout(name, source) = PackageSpec(path=joinpath(clone(name, source), get(source, "subdir", "")))

# What this environment's Project.toml holds while resolving and afterwards: its
# tracked bytes, unless a CI Enzyme mode replaces its two Enzyme sources.
resolved_project = original_project
enzyme_dir = nothing
if enzyme_mode != ""
    core = get(sources, "EnzymeCore", nothing)
    core == Dict("url" => enzyme_source["url"], "rev" => enzyme_source["rev"],
                 "subdir" => "lib/EnzymeCore") ||
        error("EnzymeCore must come from the Enzyme source's own commit, subdir lib/EnzymeCore")
    delete!(sources, "Enzyme")
    delete!(sources, "EnzymeCore")
    resolved = deepcopy(project)
    if enzyme_mode == "public"
        enzyme_dir = clone("Enzyme.jl", enzyme_source)
        readchomp(`git -C $enzyme_dir rev-parse HEAD`) == enzyme_source["rev"] ||
            error("The Enzyme clone is not at the pinned commit $(enzyme_source["rev"])")
        resolved["sources"]["Enzyme"] = Dict("path" => enzyme_dir)
        resolved["sources"]["EnzymeCore"] = Dict("path" => joinpath(enzyme_dir, "lib", "EnzymeCore"))
        # Preferences written by the installer change Enzyme_jll's build, so
        # compile nothing before them.
        ENV["JULIA_PKG_PRECOMPILE_AUTO"] = "0"
    else
        delete!(resolved["sources"], "Enzyme")
        delete!(resolved["sources"], "EnzymeCore")
    end
    resolved_project = sprint(io -> TOML.print(io, resolved))
end

paths = [checkout(name, sources[name]) for name in sort!(collect(keys(sources)))]
if enzyme_dir !== nothing
    # Same checkout for both, as the public installer requires.
    push!(paths, PackageSpec(path=joinpath(enzyme_dir, "lib", "EnzymeCore")),
          PackageSpec(path=enzyme_dir))
end
realpath(dirname(project_file)) == realpath(root) || push!(paths, PackageSpec(path=root))
if haskey(get(project, "deps", Dict()), "WarmupHMCWeb")
    push!(paths, PackageSpec(path=joinpath(root, "web")))
end

# The docs and web app need the maintained HTMXObjects closure. Keep all paths
# in the same resolve, adding AlgebraOfVega only for environments that use it.
if any(name -> haskey(get(project, "deps", Dict()), name), ("AlgebraOfVega", "HTMXObjects"))
    for (name, branch) in (("DynamicObjects", "pre-inference"), ("HTMX", "dev"),
                           ("HTMXObjects", "devibe"), ("AlgebraOfVega", "dev"))
        name == "AlgebraOfVega" && !haskey(get(project, "deps", Dict()), name) && continue
        push!(paths, checkout(name, Dict("url" => "https://github.com/nsiccha/$name.jl.git",
                                        "rev" => branch)))
    end
end

try
    # A path develop conflicts with a URL/rev source on some Pkg versions.
    # Strip only while resolving; restore the tracked project byte-for-byte.
    delete!(project, "sources")
    open(io -> TOML.print(io, project), project_file, "w")
    Pkg.develop(paths)
    # Keep declared URL sources as Git dependencies in the final manifest.
    # Restoring a URL/rev Project entry over a developed path makes source
    # metadata unreadable on Julia 1.13. The developed checkouts above supply
    # the complete unregistered closure before this batched source conversion.
    Pkg.add([PackageSpec(; url=source["url"], rev=source["rev"],
                        subdir=get(source, "subdir", nothing))
             for (_, source) in sort!(collect(sources); by=first)])
    # Develop may preserve an installed older registry release. Refresh the
    # entire manifest, including indirect dependencies and Git sources.
    Pkg.update(; mode=Pkg.PKGMODE_MANIFEST)
    # Developing the root's maintained sources temporarily adds direct deps to
    # leaf environments. Resolve with the original project, including its
    # sources, so both the dependency list and project hash match the tracked
    # input. URL sources now agree with their Git entries in the manifest.
    write(project_file, resolved_project)
    Pkg.resolve()
finally
    write(project_file, resolved_project)
end

# Pkg 1.13 adds source declarations while resolving. Match the canonical
# resolver's hash restoration after putting the tracked Project back exactly.
env = Pkg.Types.EnvCache()
project_hash = isdefined(Pkg.Types, :workspace_resolve_hash) ?
    Pkg.Types.workspace_resolve_hash(env) : Pkg.Types.project_resolve_hash(env.project)
manifest_text = read(env.manifest_file, String)
write(env.manifest_file, replace(manifest_text,
    r"^project_hash = \"[0-9a-f]+\"$"m => "project_hash = \"$project_hash\""))
Pkg.Operations.is_manifest_current(Pkg.Types.EnvCache()) === true ||
    error("Manifest does not match the restored Project.toml")
Pkg.instantiate(; allow_autoprecomp=enzyme_dir === nothing)
Pkg.dependencies()

if enzyme_mode != ""
    enzyme = only(info for info in values(Pkg.dependencies()) if info.name == "Enzyme")
    origin = enzyme.is_tracking_path ? "path $(enzyme.source)" :
             enzyme.is_tracking_repo ? "repo $(enzyme.git_source) $(enzyme.git_revision)" :
             "registry"
    println("WARMUPHMC_ENZYME ", enzyme_mode, " Enzyme ", enzyme.version, " from ", origin)
end
if enzyme_dir !== nothing
    # Enzyme.jl owns the download, its integrity checks and the machine-local
    # preferences, then checks the loaded build in a fresh process.
    environment = dirname(project_file)
    native = joinpath(enzyme_dir, "deps", "dogfood-libenzyme")
    run(`$(Base.julia_cmd()) --startup-file=no $(joinpath(native, "install.jl")) $environment`)
    run(`$(Base.julia_cmd()) --startup-file=no --project=$environment $(joinpath(native, "canaries.jl"))`)
end

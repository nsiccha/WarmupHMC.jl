# Shared setup for package, web-test, docs and research CI environments.
# Julia 1.10 ignores [sources]. Develop WarmupHMC and its maintained sources
# together on every supported version.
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

# Keep clones outside TestItemRunner's repository scan. Reuse the runner's
# temporary directory across steps; locally, retain a private temporary folder
# because the resolved Manifest must still find its paths after this exits.
const dependency_dir = haskey(ENV, "RUNNER_TEMP") ?
    joinpath(ENV["RUNNER_TEMP"], "WarmupHMC-dependencies") : mktempdir(; cleanup=false)
mkpath(dependency_dir)

function checkout(name, source)
    path = joinpath(dependency_dir, name)
    if !isdir(path)
        run(`git clone --filter=blob:none --no-checkout $(source["url"]) $path`)
    end
    run(`git -C $path fetch --depth=1 origin $(source["rev"])`)
    run(`git -C $path checkout --detach FETCH_HEAD`)
    return PackageSpec(path=joinpath(path, get(source, "subdir", "")))
end

paths = [checkout(name, sources[name]) for name in sort!(collect(keys(sources)))]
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
    write(project_file, original_project)
    Pkg.resolve()
finally
    write(project_file, original_project)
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
Pkg.instantiate()
Pkg.dependencies()

# Provenance shared by the BRM benchmark runners: which revision of each package
# was loaded, and where BRM's generated historical-inventory tables came from.

using JSON, Pkg, SHA

# Hash helper files as they load. A long run can outlive a worktree edit.
const HELPER_SHA256 = Dict{String,String}()
record_helper(path) = HELPER_SHA256[basename(path)] = bytes2hex(open(sha256, path))
record_helper(@__FILE__)

pkgdir_of(m) = dirname(dirname(pathof(m)))

gitsha(dir) = try readchomp(`git -C $dir rev-parse HEAD`) catch; "unavailable" end
gitdirty(dir, paths...) = try
    !isempty(readchomp(`git -C $dir status --porcelain -- $(collect(paths))`))
catch
    true
end

"""
    package_revision(m::Module) -> (; sha, tree_sha1, source)

The revision of the loaded package `m`, read from the active environment's
Manifest rather than from `git` in the package directory: a Git dependency is
installed as a plain tree, so `git rev-parse` there has nothing to read.

`sha` is the pinned commit (`repo-rev`) and `tree_sha1` the installed tree
(`git-tree-sha1`). A package developed by path has no tree hash in the Manifest;
its `sha` is the checkout's `HEAD`. Refuses a package that was loaded from
somewhere other than where the Manifest puts it, or a Git dependency tracked by
a branch name, because neither identifies what ran.
"""
function package_revision(m::Module)
    info = get(Pkg.dependencies(), Base.PkgId(m).uuid, nothing)
    info === nothing &&
        error("$m is not in the Manifest of $(Base.active_project())")
    loaded = realpath(pkgdir_of(m))
    realpath(info.source) == loaded || error(
        "$m was loaded from $loaded, but the Manifest of " *
        "$(Base.active_project()) resolves it to $(info.source)")
    if info.is_tracking_repo
        occursin(r"^[0-9a-f]{40}$", info.git_revision) || error(
            "$m tracks `$(info.git_revision)` of $(info.git_source), not a commit; " *
            "pin an exact commit in [sources] so the artifact can name it")
        (; sha=info.git_revision, tree_sha1=something(info.tree_hash, ""),
         source=info.git_source)
    elseif info.is_tracking_path
        (; sha=readchomp(`git -C $loaded rev-parse HEAD`), tree_sha1="", source=loaded)
    else
        (; sha="", tree_sha1=something(info.tree_hash, ""),
         source="registry $(info.version)")
    end
end

const INVENTORY_TABLES = ("translations.tsv", "model_matrix.tsv")
const INVENTORY_RECEIPT = "regeneration.json"
const REGENERATE = "julia --startup-file=no --project=bench/research/brm " *
                   "bench/research/brm/regenerate_inventory.jl <dir>"

"""
    inventory_tables(brm::Module) -> (; dir, translations, model_matrix, hashes, provenance)

Locate BRM's generated `translations.tsv` and `model_matrix.tsv`.

BRM stopped tracking both tables in `f3cdc39` (11 November 2026), and a Git
dependency's package directory is read-only, so the tables normally live in the
directory `BRMI_INVENTORY_DIR` names, written by `regenerate_inventory.jl`. Only
a BRM revision that still tracks them can serve them from its package directory.

A regenerated directory carries the receipt `regeneration.json`. The tables
are refused if the receipt names another BRM revision than the loaded one,
because their model bodies are that revision's translations. They count as dirty
if they lack a receipt or no longer hash to it.
"""
function inventory_tables(brm::Module)
    default = joinpath(pkgdir_of(brm), "research", "historical_model_inventory")
    dir = get(ENV, "BRMI_INVENTORY_DIR", default)
    missing_tables = filter(t -> !isfile(joinpath(dir, t)), collect(INVENTORY_TABLES))
    isempty(missing_tables) || error(
        "BRM's historical-inventory tables $(join(missing_tables, ", ")) are not in " *
        "$dir. BRM no longer tracks them (f3cdc39). Regenerate them for the " *
        "loaded BRM with\n    $REGENERATE\nand set BRMI_INVENTORY_DIR=<dir>.")
    translations, model_matrix = (joinpath(dir, t) for t in INVENTORY_TABLES)
    hashes = Dict(t => bytes2hex(open(sha256, joinpath(dir, t))) for t in INVENTORY_TABLES)
    receipt_path = joinpath(dir, INVENTORY_RECEIPT)
    provenance = if isfile(receipt_path)
        receipt = JSON.parsefile(receipt_path)
        loaded = package_revision(brm)
        (receipt["brm_sha"], receipt["brm_tree_sha1"]) == (loaded.sha, loaded.tree_sha1) ||
            error("The tables in $dir were generated from BRM $(receipt["brm_sha"]) " *
                  "(tree $(receipt["brm_tree_sha1"])), but BRM $(loaded.sha) " *
                  "(tree $(loaded.tree_sha1)) is loaded. Regenerate them with\n" *
                  "    $REGENERATE")
        (; source="regenerated", receipt,
         dirty=any(t -> receipt["tables_sha256"][t] != hashes[t], INVENTORY_TABLES))
    elseif dir == default
        # Only a BRM tree that still tracks the tables gets here; that tree is
        # pinned by `brm_tree_sha1`.
        (; source="package", receipt=nothing, dirty=false)
    else
        (; source="unverified", receipt=nothing, dirty=true)
    end
    provenance.dirty && @warn "BRM inventory tables are dirty: " *
        (provenance.receipt === nothing ? "no $INVENTORY_RECEIPT in $dir" :
         "they no longer match $receipt_path")
    (; dir, translations, model_matrix, hashes, provenance)
end

"""Artifact `config` fields recording the BRM/StanBlocks revisions and inventory tables."""
function revision_config(brm::Module, stanblocks::Module; inventory=nothing)
    b, s = package_revision(brm), package_revision(stanblocks)
    config = Dict{String,Any}(
        "helper_sha256" => copy(HELPER_SHA256),
        "brm_sha" => b.sha, "brm_tree_sha1" => b.tree_sha1, "brm_source" => b.source,
        "stanblocks_sha" => s.sha, "stanblocks_tree_sha1" => s.tree_sha1,
        "stanblocks_source" => s.source,
    )
    inventory === nothing && return config
    merge!(config, Dict{String,Any}(
        "inventory_dir" => inventory.dir,
        "inventory_source" => inventory.provenance.source,
        "inventory_receipt" => inventory.provenance.receipt,
        "brm_inventory_dirty" => inventory.provenance.dirty,
        "translations_sha256" => inventory.hashes["translations.tsv"],
        "model_matrix_sha256" => inventory.hashes["model_matrix.tsv"],
    ))
end

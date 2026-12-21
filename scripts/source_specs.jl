using Pkg

# Two packages can share a repository and revision but live in different subdirectories.
function git_source_specs(sources)
    return [PackageSpec(; name, url=source["url"], rev=source["rev"],
                        subdir=get(source, "subdir", nothing))
            for (name, source) in sort!(collect(sources); by=first) if haskey(source, "url")]
end

# The lint that all our documentation sites share, from the DocsFits commit that
# Project.toml pins. It needs no installed package: `julia docs/lint.jl`.
# Through git, because raw.githubusercontent.com refuses some GitHub runners (503).
using TOML
include("pages.jl")
let source = TOML.parsefile(joinpath(@__DIR__, "Project.toml"))["sources"]["DocsFits"], dir = mktempdir()
    run(`git clone -q --no-checkout $(source["url"]) $dir`)
    run(`git -C $dir checkout -q --detach $(source["rev"])`)
    include(joinpath(dir, "src", "Lint.jl"))
end
Lint.lint_docs(@__DIR__, pages; figure="AlgebraOfVega.to_json", example_contains=["::: details Reproduce"])

# Our own check: README.md lists every page.
let readme = read(joinpath(@__DIR__, "README.md"), String)
    missing_pages = [file for (_, entries) in pages for (_, file) in entries if !occursin("`$file`", readme)]
    isempty(missing_pages) || error("docs/README.md does not list $(join(missing_pages, ", "))")
end

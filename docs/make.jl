using Documenter, DocumenterVitepress, WarmupHMC

include("lint.jl") # defines `pages`

include("prepare-figures.jl")
prepare_figures()

makedocs(
    sitename = "WarmupHMC.jl",
    modules = [WarmupHMC],
    repo = Documenter.Remotes.GitHub("nsiccha", "WarmupHMC.jl"),
    format = DocumenterVitepress.MarkdownVitepress(
        repo = "github.com/nsiccha/WarmupHMC.jl", devurl = "dev", devbranch = "dev",
    ),
    pages = pages,
    checkdocs = :exports,
    warnonly = false,
)

DocumenterVitepress.deploydocs(
    repo = "github.com/nsiccha/WarmupHMC.jl", devbranch = "dev", push_preview = true,
)

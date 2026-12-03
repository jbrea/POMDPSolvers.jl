using Documenter
using POMDPSolvers

makedocs(;
    sitename="POMDPSolvers.jl",
    repo=Remotes.GitHub("jbrea", "POMDPSolvers.jl"),
    modules=[POMDPSolvers],
    format=Documenter.HTML(; prettyurls=get(ENV, "CI", nothing) == "true", edit_link="main"),
    pages=["Home" => "index.md", "Python" => "python.md", "Benchmarks" => "benchmarks.md", "Reference" => "reference.md", "Internals" => "internals.md"],
    checkdocs=:exports,
    warnonly=[:missing_docs, :cross_references],
)

deploydocs(; repo="github.com/jbrea/POMDPSolvers.jl", devbranch="main", push_preview=false)

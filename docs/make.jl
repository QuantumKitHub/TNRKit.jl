using TNRKit
using Documenter
using DocumenterCitations

bibpath = joinpath(@__DIR__, "src", "assets", "tnrkit.bib")
bib = CitationBibliography(bibpath; style = :authoryear)

makedocs(;
    sitename = "TNRKit.jl",
    modules = [TNRKit], # errors if a docstring is missing from the `Pages` lists in `docs/src/lib`
    pages = [
        "Home" => "index.md"
        "Quantum 1+1D" => "quantum_1D.md"
        "CFT Data" => "cft.md"
        "Finalizers" => "finalizers.md"
        "Library" => [
            "Overview" => "lib/lib.md",
            "TNR schemes" => "lib/schemes.md",
            "CTM methods" => "lib/ctm.md",
            "Spin and vertex models" => "lib/spin_models.md",
            "Field theories and quantum models" => "lib/field_models.md",
            "Utilities" => "lib/utility.md",
        ]
        "References" => "references.md"
    ],
    plugins = [bib]
)

deploydocs(; repo = "github.com/QuantumKitHub/TNRKit.jl.git", push_preview = true)

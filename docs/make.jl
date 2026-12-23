using BigRiverEssence
using Documenter

# Copy README into the documentation home page.
open(joinpath(@__DIR__, "src", "index.md"), "w") do io
	write(io, read(joinpath(@__DIR__, "..", "README.md"), String))
end

makedocs(;
	modules = [BigRiverEssence],
	sitename = "BigRiverEssence.jl",
	pages = [
		"Home" => "index.md",
		"Canonical Correlation Analysis (CCA)" => "cca_tutorial.md",
		"Joint and Individual Variation Explained (JIVE)" => "jive_tutorial.md",
		"Multi-Omics Factor Analysis (MOFA)" => "mofa_tutorial.md",
		"Nonnegative Matrix Factorization (NMF)" => "nmf_tutorial.md",
		"Partial Least Squares Discriminant Analysis (PLSDA)" => "plsda_tutorial.md",
		"Partial Least Squares Kernel Regression (PLSkern)" => "plskern_tutorial.md",
		"Penalized Matrix Decomposition (PMD)" => "pmd_tutorial.md",
		"Principal Component Analysis (PCA)" => "pca_tutorial.md",
		"Sparse Canonical Correlation Analysis (SCCA)" => "scca_tutorial.md",
		"Sparse Partial Least Squares Discriminant Analysis (SPLSDA)" => "splsda_tutorial.md",
		"Sparse Principal Component Analysis (SPC)" => "spc_tutorial.md",
		"API Reference" => "api.md",
	],
)

deploydocs(;
	repo = "github.com/senresearch/BigRiverEssence.jl.git",
	devbranch = "main",
	devurl = "dev",
)

# BigRiverEssence.jl

Working outline for expansion into prose. Points describe the MOFA implementation branch. Bracketed items need author input or verification before becoming manuscript claims.

## Summary

Biological studies often measure thousands of molecular features, such as gene expression levels, proteins, or metabolites, in relatively few individuals. These measurements are frequently correlated, creating challenges for statistical analysis and interpretation. When the number of features exceeds the number of samples, conventional regression methods can become underdetermined, motivating approaches that reduce dimensionality, select informative features, and capture relationships among measurements.

BigRiverEssence.jl is a Julia package for extracting low-dimensional structure, identifying informative features, relating measurements to outcomes, and integrating multiple datasets. It provides methods for dimension reduction, matrix decomposition, supervised analysis, cross-dataset association, and multi-omics integration. The package serves researchers and analysts working with high-dimensional data, particularly in biological and omics research.

BigRiverEssence combines efficient numerical implementations with a small set of runtime dependencies, facilitating its use within existing Julia workflows. Its computational design emphasizes reducing execution time and memory allocations. Numerical validation against established implementations and reproducible examples support reliable use and interpretation within the broader BigRiver ecosystem.




## Statement of need

High-dimensional omics data present several statistical challenges. Strong correlations among variables can produce unstable coefficient estimates and complicate interpretation, while having more features than samples increases the risk of overfitting and limits the use of unregularized regression. Integrating measurements from different assays introduces further challenges, including differences in scale, assay-specific variation, and incomplete observations. Researchers therefore need complementary methods to summarize variation, identify features associated with outcomes, and distinguish shared from assay-specific structure.

Established software addresses many of these needs, with implementations distributed across Julia, R, and Python. Combining tools across languages can introduce additional environment, dependency, and data-conversion requirements. Within Julia, a package with a small runtime dependency set can facilitate incorporation into larger analytical workflows. BigRiverEssence addresses this need by bringing together methods for dimension reduction, sparse decomposition, supervised analysis, and multi-omics integration, with accessible fitted outputs and explicit preprocessing and model settings.

Computational cost also matters when fitting models repeatedly or analyzing larger matrices. In the recorded Apple M1 benchmarks, fixed-rank JIVE on the breast cancer dataset required a minimum of 12.10 seconds with BigRiverEssence, compared with 80.66 seconds using `r.jive`, across five fits per implementation. This example illustrates the potential benefit of efficient implementations for practical analysis.

BigRiverEssence is intended to support biological data exploration and modeling within the BigRiver ecosystem. Its Gaussian MOFA implementation additionally accommodates missing measurements, allowing patients with incomplete assays to contribute their available observations. This capability is specific to MOFA. In the CLL tutorial, all 200 patients contribute to the analysis, although only 121 have measurements from all three assay

## State of the field

Methods for high-dimensional analysis are available across Julia, R, and Python, through both specialized packages and broader statistical toolkits. For example, [Jchemo.jl](https://github.com/mlesnoff/Jchemo.jl) provides preprocessing, dimension reduction, regression, and classification methods for chemometrics and machine learning, including improved-kernel partial least squares regression. Incorporating this functionality into another package also introduces Jchemo’s required dependencies. BigRiverEssence takes a focused approach to numerical computation declaring four direct runtime dependencies—LinearAlgebra, Statistics, Random, and SpecialFunctions—supporting integration into larger Julia workflows with a small dependency footprint.

For integrating multiple datasets, [r.jive](https://cran.r-project.org/package=r.jive) implements the Joint and Individual Variation Explained decomposition introduced by [Lock et al. (2013)](https://doi.org/10.1214/12-AOAS597). It separates shared and dataset-specific structure and provides rank-selection and visualization tools. Python’s [mvdr](https://github.com/idc9/mvdr) provides the related Angle-Based JIVE algorithm, AJIVE. BigRiverEssence implements iterative JIVE, with numerical validation against r.jive. In four recorded Apple M1 benchmark cases, its fixed-rank implementation achieved 4.8–11.4-fold speedups over r.jive. Runtime allocation profiling recorded 63–71% fewer allocated bytes and 61–81% fewer allocation events, although accounting differs between Julia and R.

The R package [mixOmics](https://doi.org/10.1371/journal.pcbi.1005752) offers a broad framework for omics exploration, feature selection, and integration, including PLS discriminant analysis and sparse PLS discriminant analysis. BigRiverEssence implements these methods within Julia and validates their outputs against mixOmics. Across the recorded benchmark cases, BigRiverEssence achieved 4.2–16.4-fold speedups for PLS-DA and 4.9–11.0-fold speedups for sparse PLS-DA. These measurements describe the tested configurations and hardware.

These tools establish the statistical foundations and reference implementations for BigRiverEssence. The motivation for a separate package is to combine complementary methods in a Julia numerical library whose dependency choices and computational design support incorporation into the BigRiver ecosystem. Its contribution lies in implementing established methods with reusable workspaces, efficient matrix operations, numerical validation, and reproducible examples. The statistical methods remain attributable to their original developers.


Sparse multivariate methods provide another example of the need addressed by BigRiverEssence. The penalized matrix decomposition framework of [Witten, Tibshirani, and Hastie (2009)](https://doi.org/10.1093/biostatistics/kxp008) supports sparse principal components and canonical correlation analysis, allowing researchers to identify informative subsets of variables. These methods are implemented in R’s [PMA](https://cran.r-project.org/package=PMA) package, while Python’s [sparsecca](https://github.com/teekuningas/sparsecca) provides related sparse canonical correlation routines. For researchers working in Julia, using these implementations introduces additional language environments and data-transfer requirements. BigRiverEssence provides native Julia implementations of PMD, sparse PCA, and sparse CCA, with numerical validation against PMA and reusable computational buffers to reduce repeated allocation.

The recorded benchmarks illustrate the computational benefit for a biological analysis. On the nutrimouse gene-expression and lipid dataset, sparse CCA required approximately 0.171 milliseconds with BigRiverEssence, compared with 6.288 milliseconds using PMA and 6.532 milliseconds using sparsecca. These correspond to approximately 36.8-fold and 38.2-fold speedups, respectively. The measurements represent minimum fit times across five fits on an Apple M1 system under the benchmarked settings.

BigRiverEssence is designed to support analyses that move between several statistical questions within the same Julia workflow. A researcher may first summarize variation, then select features associated with an outcome, and subsequently investigate relationships across assays. Bringing these capabilities into one numerical package allows researchers to access fitted quantities, including scores, loadings, and coefficients, for further analysis without introducing additional language environments. This combination of complementary methods, a small runtime dependency set, and computational strategies that limit intermediate storage motivates its development as a component of the BigRiver ecosystem.

## Software design

BigRiverEssence is organized as a Julia module containing ten statistical methods, each implemented in a separate source file. Public fitting functions are supported by internal numerical helpers, while method-specific structs expose results such as scores, loadings, variances, ranks, and convergence diagnostics. The main branch has four direct runtime dependencies—LinearAlgebra, Statistics, SpecialFunctions, and Random. Plotting tools, language interfaces, and external reference implementations are kept outside the core runtime requirements.

The numerical implementations emphasize reuse of computational storage. Output arrays and scratch buffers are generally allocated before iterative loops and reused through in-place multiplication, copying, broadcasting, and array views. Several methods use BLAS rank-one updates for deflation. Internal preprocessing and residual arrays preserve supplied measurements while allowing destructive updates to working data, accepting additional storage as a trade-off for input preservation.

PCA selects its decomposition according to matrix dimensions, using covariance decomposition when observations are at least as numerous as features and direct singular value decomposition (SVD) otherwise. The covariance path applies a mean correction to X'X, avoiding a complete centered data copy, and requests only the leading eigenpairs. Users can explicitly select SVD when numerical conditioning makes covariance calculations less desirable. PMD and sparse PCA similarly initialize directions through the smaller observation-space or feature-space Gram matrix. PMD combines alternating matrix-vector updates with binary-search soft thresholding. Standard sparse PCA uses residual deflation, while its orthogonal variant projects observation factors away from previously extracted factors. Explained variation accounts for nonorthogonal sparse loadings.

Improved-kernel PLS regression provides two computational paths. Algorithm 1 obtains predictor loadings through products involving the centered data. Algorithm 2 precomputes the predictor Gram matrix, requiring additional feature-by-feature storage but reducing subsequent loading calculations when the number of predictors is small. Providing both paths allows users to choose according to their data dimensions and memory constraints. Stored preprocessing statistics and factor matrices support prediction and transformation of new observations.

PLS-DA and sparse PLS-DA share class encoding, centering/scaling, and convergence helpers. Explicit class ordering supports consistent label interpretation, and constant columns are handled during scaling. Both methods reuse arrays during alternating loading updates. PLS-DA deflates predictor and response blocks using predictor scores, while sparse PLS-DA deflates only predictors. The sparse implementation supports component-specific feature-count targets through soft thresholding, with explicit handling of tied magnitudes.

Classical CCA offers SVD and covariance formulations. The default SVD path operates on centered views and their row-space overlap. The covariance path solves a generalized eigenproblem on the smaller variable set and uses Cholesky solves without explicitly forming covariance inverses. These alternatives expose a trade-off between direct data decomposition and covariance-based computation. Sparse CCA uses successive matrix-vector products during iterative updates and an observation-space initialization when both views have more features than observations. Scratch vectors are reused, although its deflation procedure still allocates enlarged working matrices.

JIVE compresses blocks containing more features than observations into observation-sized coordinates before alternating between joint and individual updates. This reduces the dimensions of repeatedly decomposed matrices. Results are subsequently mapped back to the original feature space. Residual and projection buffers are reused, and ranks can be supplied or estimated through permutation tests.

Nonnegative matrix factorization (NMF) uses alternating coordinate descent with an internally transposed feature factor, supporting column-based updates suited to Julia’s column-major storage. Gram matrices, cross-products, and gradient buffers are reused, while reconstruction error is accumulated without constructing the full reconstructed matrix. Random, NNDSVD-based, and custom initialization are supported. Projected-gradient stopping and stored convergence diagnostics help assess fitting. New observations are transformed by estimating their observation factors while holding the learned feature factor fixed, preserving a common representation between training and subsequent data.

Shared helpers provide loading-sign normalization for PCA and sparse PCA and VIP scores for both discriminant model types. Most fitting functions target dense Float64 matrices, while sparse PCA accepts broader numerical inputs. Verification combines mathematical identities, reconstruction and input-preservation checks, and comparisons with established implementations within specified tolerances. Saved reference outputs allow normal testing without R or Python. Aqua checks and continuous integration across multiple Julia versions and operating systems support maintenance.




## Research impact statement

- Lead with actual research use. [Name the project or group, scientific question, role of BigRiverEssence, and a publication, analysis, repository, or other supporting record.]
- Give one concrete example of capability. The CLL tutorial integrates drug response, RNA expression, and DNA methylation for 200 patients, including patients with incomplete assays. Only 121 have all three assays.
- Summarize the benchmark design using matched datasets and settings, small through large simulations, real datasets, recorded environments, and numerical validation.
- Consider one compact performance result. In the previously reviewed standalone Apple M1 results, BigRiverEssence recorded the lowest minimum fit time in 39 of 40 cases. [Verify the final cited snapshot and settings.]
- State the limits of that result. It concerns ten methods and excludes MOFA, reports minima of five fits on one machine, and does not establish performance across hardware. Cross-language allocator measurements have different meanings. NMF uses a shared peak-RSS protocol.
- Mention supported integrations, presentations, or external feedback where documented. [Identify evidence and distinguish demonstrations from research adoption.]

## AI usage disclosure

- Record the AI tools and model versions used for software, tests, documentation, and manuscript work. [Confirm the full history with all authors.]
- Describe the specific assistance, including this manuscript planning and outline preparation, and any drafting, editing, code generation, or refactoring that occurred.
- Explain the human checks performed on AI-assisted output. [Identify the relevant code review, numerical tests, reference verification, and manuscript review.]
- State who made the scientific and architectural decisions and takes responsibility for the work. [Confirm with the authors before writing the final statement.]

## Acknowledgements

- Identify financial support and grant numbers. [Confirm exact funder and award details.]
- Describe relevant institutional or computational support, including the internship setting if appropriate. [Confirm names and the intended credit.]
- Credit contributors whose help is not represented through authorship, such as testing, data preparation, or feedback. [Confirm contributions and permission to name individuals.]
- Record any relevant sponsor involvement and conflicts for the submission. [Confirm the details with all authors.]

## References

- Collect the original methodological references for the algorithms discussed in the paper, using the package README as a starting list.
- Include software references for the alternatives and numerical comparison tools discussed in State of the field and Software design.
- Include MOFA and MOFA+ references and the CLL data source if that example is used.
- Include sources for other datasets if their results appear in the manuscript or figure.
- Cite the exact benchmark materials supporting performance claims, and add the software release archive when available.
- Verify authors, titles, full venue names, publication details, and full DOIs before preparing the bibliography.

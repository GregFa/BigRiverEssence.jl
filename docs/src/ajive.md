# Angle-Based Joint and Individual Variation Explained (AJIVE)

AJIVE decomposes measurements on the same samples into **joint**,
**individual**, and **residual** variation. It compares the score subspaces
of the blocks to identify shared patterns.

Supply at least two finite matrices in the same sample order and an initial
signal rank for each block. By default, [`ajive`](@ref) centers each feature
across samples without scaling the blocks. Use `center=false` to keep the
original values or `orientation=:samples_by_features` for samples in rows.

For prepared data blocks

```math
X_k \in \mathbb{R}^{p_k \times n}, \qquad k=1,\ldots,K,
```

the rows correspond to features and the columns correspond to the same ``n`` samples in every block. AJIVE models each block as

```math
X_k = J_k + I_k + E_k,
```

where

- ``J_k`` is the variation that is joint across all blocks,
- ``I_k`` is structured variation specific to block ``k``,
- ``E_k`` is residual variation.

Each joint component uses the same score basis. Within a block the individual
score space is orthogonal to that basis. Individual spaces from different
blocks can overlap.

## Step 1. Initial signal spaces

Each data block is first approximated by a low-rank SVD.

For block ``k``,

```math
X_k = U_k \Sigma_k V_k^\top.
```

An initial signal rank ``\tilde r_k`` is selected, and only the leading ``\tilde r_k`` singular components are retained:

```math
\widetilde A_k
=
\widetilde U_k
\widetilde \Sigma_k
\widetilde V_k^\top.
```

The columns of ``\widetilde V_k \in \mathbb{R}^{n \times \tilde r_k}``
form an orthonormal basis for the estimated score space of block ``k``.
Each initial rank must satisfy ``1 \le \tilde r_k < \min(p_k,n)`` and cannot
exceed the numerical rank of the prepared block.

The initial ranks determine how much variation is treated as signal before joint
and individual variation are separated. If an initial rank is too small, joint signal
may be omitted. If it is too large, individual variation or noise may enter the
subsequent joint-space calculation.

AJIVE uses the midpoint of the adjacent singular values as its threshold for block ``k``.

```math
t_k
=
\frac{\sigma_{\tilde r_k}+\sigma_{\tilde r_k+1}}{2},
```

where ``\sigma_j`` denotes the ``j``-th singular value of ``X_k``.

If the two singular values coincide, the choice of retained subspace is
nonunique. Choose an initial rank at a gap in the spectrum when possible.

## Step 2. Candidate joint directions

AJIVE identifies joint variation by comparing the estimated score subspaces
from Step 1.

The score bases are stacked vertically:

```math
M =
\begin{bmatrix}
\widetilde V_1^\top \\
\widetilde V_2^\top \\
\vdots \\
\widetilde V_K^\top
\end{bmatrix}.
```

An SVD is then computed:

```math
M = U_M \Sigma_M V_M^\top.
```

The singular values of ``M`` measure how strongly a direction is represented across the block-specific signal subspaces. For ``K`` blocks, a squared singular value close to ``K`` indicates a direction that is strongly shared across the blocks.

The first ``\min_k \tilde r_k`` right singular vectors of ``M`` are eligible
as candidate directions. Supplying an integer `joint_rank` selects that many
leading directions and skips both simulations.

With `joint_rank=:auto` or `nothing`, the default is 1,000 draws for each bound.
Pass a seeded `rng` to reproduce the simulations in the same environment.

1. **Random-direction bound.** For each draw, stack the transposes of independent
   random orthonormal bases of sizes ``n \times \tilde r_k``. The default threshold
   ``T_R`` is the 95th percentile of the largest squared singular value of this stack.
   The simulation uses dimension ``n`` even though centering confines observed scores
   to a space of dimension ``n-1``. For large initial ranks, centered score spaces
   can intersect by dimension alone.
2. **Wedin perturbation bound.** Draw bases in the orthogonal complements of the
   retained left and right singular vectors. Divide the larger of the two projected
   operator norms by the smallest retained singular value and clip the ratio at
   one to obtain ``b_k``. The default threshold ``T_W`` is the 5th percentile of
   ``K-\sum_k b_k^2``. The draws require ``p_k \ge 2\tilde r_k`` and
   ``n \ge 2\tilde r_k`` for every block.

A squared singular value must strictly exceed ``T_R`` and normally also ``T_W``.
For noiseless shared signals both the statistic and ``T_W`` can round to ``K``.
The Wedin comparison accepts a tie when both values are at least
`K - 16 * eps(Float64) * K`. The field `m.rank_diagnostics.combined_threshold`
stores ``\max(T_R,T_W)`` before the roundoff adjustment.

## Step 3. Identifiability and decomposition

By default, AJIVE keeps a candidate direction ``v_j`` only when
``\|X_k v_j\|_2 > t_k`` in every block. Set `check_joint_identifiability=false`
to skip this check. The surviving directions form the columns of ``V_J``.
The final rank is `m.r`. Recover the candidate rank as
`m.r + length(m.dropped_joint)`.

After the joint score basis ``V_J`` has been identified, each data block is projected onto the joint score subspace.

The joint component of block ``k`` is

```math
\widehat J_k
=
X_k V_J V_J^\top.
```

In an implementation, the projection matrix ``V_JV_J^\top`` does not need to be formed
explicitly. The equivalent computation

```math
\widehat J_k
=
(X_kV_J)V_J^\top
```

is more memory-efficient.

The joint variation is then removed:

```math
X_k^\perp
=
X_k - \widehat J_k.
```

Let ``X_k^\perp = U_{I,k}\Sigma_{I,k}V_{I,k}^\top`` be its thin SVD.
The individual rank ``q_k`` counts singular values strictly above ``t_k`` unless
you supply `indiv_ranks`. The retained factors give

```math
\widehat I_k =
U_{I,k}[:,1:q_k]\,\Sigma_{I,k}[1:q_k,1:q_k]\,V_{I,k}[:,1:q_k]^\top.
```

Explicit individual ranks must be supported by the numerical rank of
``X_k^\perp``. Both initial and explicit individual rank checks use the cutoff
`max(pₖ, n) * eps(Float64) * σ₁(Xₖ)` based on the prepared block.

The remaining variation is assigned to the residual:

```math
\widehat E_k
=
X_k
-
\widehat J_k
-
\widehat I_k.
```

The final AJIVE decomposition is therefore

```math
\boxed{
X_k
=
\widehat J_k
+
\widehat I_k
+
\widehat E_k
}.
```

## Working with a fit

The following example uses two blocks with one shared score direction.

```@example ajive
using BigRiverEssence, Random
rng = MersenneTwister(42)
score = randn(rng, 1, 30)
Xs = [randn(rng, p, 1) * score for p in (6, 8)]
m = ajive(Xs; init_ranks = [1, 1], rng = rng)
(m.r, m.ri, m.rank_diagnostics.combined_threshold)
```

All components use features in rows and samples in columns. Add the stored
feature means to recover the original values in that orientation. The means
are zero when centering is disabled.

```@example ajive
all((m.J[k] + m.I[k] + m.E[k]) .+ m.means[k] ≈ Xs[k] for k in eachindex(Xs))
```

## Reference

Feng, Q., Jiang, M., Hannig, J., & Marron, J. S. (2018).
*Angle-based joint and individual variation explained.* Journal of Multivariate Analysis, 166, 241–265. https://doi.org/10.1016/j.jmva.2018.03.008

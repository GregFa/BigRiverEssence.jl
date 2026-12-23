using LinearAlgebra, Random, Statistics

"""
    ajive_fixture(rng, n, features, r, ri; centered=true, noise=0.0, partial=false)

Generate features × samples blocks with joint rank `r` and individual ranks
`ri`. All distinct score directions are mutually orthogonal. With `partial=true`,
the first individual score is shared by blocks 1 and 2 only. With `centered=true`,
the scores and noise are also orthogonal to the constant sample vector.
`noise` specifies the Frobenius norm of the added noise relative to each
block's signal. Return the observations and their ground-truth decomposition.
"""
function ajive_fixture(rng, n, features, r, ri; centered = true, noise = 0.0, partial = false)
    length(features) == length(ri) >= 2 || throw(ArgumentError("provide one individual rank per block"))
    r >= 0 && all(>=(0), ri) || throw(ArgumentError("ranks must be nonnegative"))
    isfinite(noise) && noise >= 0 || throw(ArgumentError("invalid noise level"))
    init_ranks = r .+ ri
    all(1 .<= init_ranks .<= features) || throw(ArgumentError("each signal rank must fit its block"))
    if partial && (length(ri) < 3 || min(ri[1], ri[2]) == 0)
        throw(ArgumentError("partial sharing needs three blocks and positive first two individual ranks"))
    end
    total = r + sum(ri) - partial
    total + centered <= n || throw(ArgumentError("too few samples for orthogonal scores"))

    Z = randn(rng, n, total)
    # Include the constant vector first so the remaining QR columns have mean zero.
    Q = Matrix(qr(centered ? hcat(ones(n), Z) : Z).Q)
    scores = Matrix(Q[:, (1 + centered):end]')
    S = scores[1:r, :]
    Si, J, individual, E = (Vector{Matrix{Float64}}(undef, length(features)) for _ in 1:4)
    start = r + 1
    for (k, (p, q)) in enumerate(zip(features, ri))
        if partial && k == 2
            Si[k] = vcat(Si[1][1:1, :], scores[start:(start + q - 2), :])
            start += q - 1
        else
            Si[k] = scores[start:(start + q - 1), :]
            start += q
        end
        # Orthonormal loadings keep the signal strengths independent of block size.
        L = Matrix(qr(randn(rng, p, r + q)).Q)
        J[k] = L[:, 1:r] * S
        individual[k] = 0.8 * L[:, (r + 1):end] * Si[k]
        Z = randn(rng, p, n)
        centered && (Z .-= mean(Z, dims = 2))
        Z .*= noise * norm(J[k] + individual[k]) / norm(Z)
        E[k] = Z
    end
    return (; Xs = J + individual + E, J, I = individual, E, S, Si, r, ri, init_ranks)
end

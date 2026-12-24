# Tests for AJIVE decomposition and automatic joint-rank selection.

include("ajive_utils.jl")

function make_ajive_data(; seed = 321)
    rng = MersenneTwister(seed)
    n = 12
    p1, p2 = 9, 8
    r = 2
    r1, r2 = 2, 2

    # Build exactly orthogonal score spaces: two joint directions followed by
    # two individual directions for each block.  QR makes the intended row
    # spaces exact while leaving arbitrary feature loadings.
    Q = Matrix(qr(randn(rng, n, r + r1 + r2)).Q)[:, 1:(r + r1 + r2)]
    S = transpose(Q[:, 1:r])
    S1 = transpose(Q[:, (r + 1):(r + r1)])
    S2 = transpose(Q[:, (r + r1 + 1):(r + r1 + r2)])

    U1 = randn(rng, p1, r)
    U2 = randn(rng, p2, r)
    W1 = randn(rng, p1, r1)
    W2 = randn(rng, p2, r2)

    J1 = U1 * S
    J2 = U2 * S
    I1 = W1 * S1
    I2 = W2 * S2
    X1 = J1 + I1
    X2 = J2 + I2

    return (; X1, X2, J1, J2, I1, I2, S, r, r1, r2)
end

@testset "AJIVE deterministic core recovers exact joint and individual subspaces" begin
    d = make_ajive_data()
    m = BigRiverEssence.ajive([d.X1, d.X2];
        init_ranks = [d.r + d.r1, d.r + d.r2],
        joint_rank = d.r,
        center = false)

    @test m isa BigRiverEssence.Ajive
    @test m.r == d.r
    @test m.ri == [d.r1, d.r2]

    # AJIVE bases can rotate within a repeated-singular-value joint subspace, so
    # compare projection matrices rather than individual score vectors.
    P_est = transpose(m.S) * m.S
    P_true = transpose(d.S) * d.S
    @test norm(P_est - P_true) < tol_ord

    @test norm(m.J[1] - d.J1) < 1e-7
    @test norm(m.J[2] - d.J2) < 1e-7
    @test norm(m.I[1] - d.I1) < 1e-7
    @test norm(m.I[2] - d.I2) < 1e-7

    # Exact reconstruction and joint ⟂ individual score spaces.
    for b in 1:2
        X = b == 1 ? d.X1 : d.X2
        @test norm(X - m.J[b] - m.I[b] - m.E[b]) < tol_ord
        @test norm(m.S * transpose(m.Si[b])) < 1e-7
        @test norm(m.J[b] - m.U[b] * m.S) < 1e-7
        @test norm(m.I[b] - m.Wi[b] * m.Si[b]) < 1e-7
    end
end

@testset "AJIVE orientation conversion gives the same canonical decomposition" begin
    d = make_ajive_data(seed = 99)

    a = BigRiverEssence.ajive([d.X1, d.X2];
        init_ranks = [4, 4], joint_rank = 2,
        orientation = :features_by_samples, center = true)

    b = BigRiverEssence.ajive([transpose(d.X1), transpose(d.X2)];
        init_ranks = [4, 4], joint_rank = 2,
        orientation = :samples_by_features, center = true)

    @test a.r == b.r
    @test a.ri == b.ri
    @test a.thresholds ≈ b.thresholds
    @test transpose(a.S) * a.S ≈ transpose(b.S) * b.S
    for k in 1:2
        @test a.J[k] ≈ b.J[k]
        @test a.I[k] ≈ b.I[k]
        @test a.E[k] ≈ b.E[k]
    end
end

@testset "AJIVE Step-1 thresholds use adjacent singular-value midpoints" begin
    d = make_ajive_data(seed = 7)
    Xc, _, _ = BigRiverEssence._ajive_prepare_blocks([d.X1, d.X2]; center = false)
    _, _, _, thresholds, init_svals =
        BigRiverEssence._ajive_initial_signal_svd(Xc, [4, 4])

    for b in 1:2
        @test thresholds[b] ≈ (init_svals[b][4] + init_svals[b][5]) / 2
    end
end

@testset "AJIVE joint rank zero" begin
    d = make_ajive_data(seed = 16)
    m = BigRiverEssence.ajive([d.X1, d.X2];
        init_ranks = [4, 4], joint_rank = 0, center = false)

    @test m.r == 0
    @test size(m.S) == (0, size(d.X1, 2))
    @test all(iszero, m.J[1])
    @test all(iszero, m.J[2])
    for b in 1:2
        X = b == 1 ? d.X1 : d.X2
        @test X ≈ m.I[b] + m.E[b]
    end
end

@testset "AJIVE argument validation" begin
    rng = MersenneTwister(12)
    X1 = randn(rng, 7, 10)
    X2 = randn(rng, 5, 10)

    @test_throws ArgumentError BigRiverEssence.ajive([X1]; init_ranks = [2], joint_rank = 1)
    @test_throws ArgumentError BigRiverEssence.ajive([X1, X2]; init_ranks = [2], joint_rank = 1)
    @test_throws ArgumentError BigRiverEssence.ajive([X1, X2]; init_ranks = [2, 2], joint_rank = 3)
    @test_throws ArgumentError BigRiverEssence.ajive([X1, randn(rng, 5, 9)]; init_ranks = [2, 2], joint_rank = 1)
    @test_throws ArgumentError BigRiverEssence.ajive([X1, X2]; init_ranks = [2, 2], joint_rank = 1, orientation = :bad)
end

@testset "AJIVE does not mutate caller inputs" begin
    d = make_ajive_data(seed = 44)
    X1 = copy(d.X1)
    X2 = copy(d.X2)
    X1_before = copy(X1)
    X2_before = copy(X2)

    BigRiverEssence.ajive([X1, X2]; init_ranks = [4, 4], joint_rank = 2)
    @test X1 == X1_before
    @test X2 == X2_before
end


@testset "AJIVE random-direction largest singular value calculation" begin
    rng = MersenneTwister(100)
    Q1 = BigRiverEssence._ajive_random_orthonormal(30, 3, rng)
    Q2 = BigRiverEssence._ajive_random_orthonormal(30, 4, rng)
    M = vcat(transpose(Q1), transpose(Q2))

    direct = svdvals(M)[1]^2
    fast = BigRiverEssence._ajive_largest_svalsq(M)
    @test fast ≈ direct
    @test BigRiverEssence._ajive_largest_svalsq(Matrix(M')) ≈ direct
    @test transpose(Q1) * Q1 ≈ Matrix{Float64}(I, 3, 3)
    @test transpose(Q2) * Q2 ≈ Matrix{Float64}(I, 4, 4)
end

@testset "AJIVE random-direction samples are reproducible and bounded" begin
    dims = [2, 3, 4]
    rng1 = MersenneTwister(2026)
    rng2 = MersenneTwister(2026)

    a = BigRiverEssence._ajive_random_direction_samples(40, dims;
        n_samples = 50, rng = rng1)
    b = BigRiverEssence._ajive_random_direction_samples(40, dims;
        n_samples = 50, rng = rng2)

    @test a == b
    @test length(a) == 50
    @test all(x -> 1.0 <= x <= length(dims) + 100eps(Float64), a)
end

@testset "AJIVE random-direction workspace reuse" begin
    # Compare both Gram matrix orientations and the square case with a
    # direct SVD of the stacked bases, using the same Gaussian draws.
    for (n, dims) in ((40, [1, 4, 2]), (12, [5, 3, 4]), (9, [4, 3, 4]))
        rng = MersenneTwister(47)
        ref_rng = copy(rng)
        samples = BigRiverEssence._ajive_random_direction_samples(n, dims;
            n_samples = 12, rng = rng)
        expected = map(1:12) do _
            bases = [Matrix(qr(randn(ref_rng, n, r)).Q) for r in dims]
            M = reduce(vcat, transpose.(bases))
            first(svdvals(M))^2
        end
        @test samples ≈ expected rtol = tol_ord
        @test rand(rng, UInt64) == rand(ref_rng, UInt64)
    end
end

@testset "AJIVE random-direction bound is requested quantile" begin
    rng = MersenneTwister(17)
    threshold, samples = BigRiverEssence._ajive_random_direction_bound(
        50, [3, 4]; n_samples = 100, percentile = 0.95, rng = rng)

    @test threshold ≈ quantile(samples, 0.95)
    @test 1.0 <= threshold <= 2.0 + 100eps(Float64)

    # A perfectly common direction across two blocks has squared singular value
    # 2, so it must meet or exceed any random-direction threshold for K=2.
    @test threshold <= 2.0 + 100eps(Float64)
end

@testset "AJIVE random-direction validation" begin
    rng = MersenneTwister(1)
    @test_throws ArgumentError BigRiverEssence._ajive_random_direction_samples(0, [2, 2]; rng = rng)
    @test_throws ArgumentError BigRiverEssence._ajive_random_direction_samples(10, [2]; rng = rng)
    @test_throws ArgumentError BigRiverEssence._ajive_random_direction_samples(10, [2, 11]; rng = rng)
    @test_throws ArgumentError BigRiverEssence._ajive_random_direction_samples(10, [2, 2]; n_samples = 0, rng = rng)
    @test_throws ArgumentError BigRiverEssence._ajive_random_direction_bound(10, [2, 2]; percentile = 0.0, rng = rng)
    @test_throws ArgumentError BigRiverEssence._ajive_random_direction_bound(10, [2, 2]; percentile = 1.0, rng = rng)
end

@testset "AJIVE Wedin orthogonal draws and operator norms" begin
    B = BigRiverEssence
    rng = MersenneTwister(1)
    basis = Matrix(qr(randn(rng, 8, 4)).Q)
    Q = B._ajive_random_orthogonal_subspace(basis, 4, rng)
    @test size(Q) == (8, 4)
    @test Q' * Q ≈ I
    @test norm(basis' * Q) < tol_ord
    @test_throws ArgumentError B._ajive_random_orthogonal_subspace(basis[1:7, :], 4, rng)

    # Each complement has exactly two dimensions, so every draw recovers
    # the same largest discarded singular value, independently of the basis.
    X = Matrix(Diagonal([8.0, 4.0, 2.0, 1.0]))
    U, s, V, _, _ = B._ajive_initial_signal_svd([X], [2])
    draws = B._ajive_wedin_samples(X, U[1], s[1], V[1]; n_samples = 20, rng = rng)
    @test draws ≈ fill(0.5, 20)
    @test B._ajive_wedin_samples(X, U[1], [8.0, 0.0], V[1];
        n_samples = 3, rng = rng) == ones(3)

    # A near-singular projected draw can amplify leakage from the leading
    # signal. Even with a weak fourth component there is no true noise.
    Xweak = basis * Diagonal([1.0, 0.1, 1e-4, 1e-13]) * Matrix(qr(randn(rng, 8, 4)).Q)'
    U, s, V, _, _ = B._ajive_initial_signal_svd([Xweak], [4])
    weak = B._ajive_wedin_samples(Xweak, U[1], s[1], V[1]; n_samples = 100, rng = rng)
    @test maximum(weak) < 0.05
end

@testset "AJIVE Wedin operator norms across scales" begin
    rng = MersenneTwister(23)
    for r in (1, 3), scale in (0.0, 1e-200, 1.0, 1e200)
        A = scale * randn(rng, 17, r)
        expected = opnorm(A)
        @test BigRiverEssence._ajive_wedin_opnorm!(A) ≈ expected rtol = tol_ord
    end
end

@testset "AJIVE Wedin workspace reuse" begin
    B = BigRiverEssence
    # Evaluate the two projections directly, independently of the reused buffers.
    function reference_draw(rng, H)
        Z = randn(rng, size(H))
        Q = Matrix(qr(Z - H * (H' * Z)).Q)
        return Matrix(qr(Q - H * (H' * Q)).Q)
    end

    for (p, n, r) in ((7, 13, 1), (17, 9, 3), (8, 8, 4))
        X = randn(MersenneTwister(12), p, n)
        F = svd(X)
        U, s, V = F.U[:, 1:r], F.S[1:r], F.V[:, 1:r]
        inputs = copy.((X, U, s, V))
        rng = MersenneTwister(41)
        ref_rng = copy(rng)
        draws = B._ajive_wedin_samples(X, U, s, V; n_samples = 12, rng = rng)
        expected = map(1:12) do _
            Vstar = reference_draw(ref_rng, V)
            Ustar = reference_draw(ref_rng, U)
            min(max(opnorm(X * Vstar), opnorm(X' * Ustar)) / s[end], 1.0)
        end
        @test draws ≈ expected rtol = tol_ord
        @test rand(rng, UInt64) == rand(ref_rng, UInt64)
        @test (X, U, s, V) == inputs
    end
end

@testset "AJIVE automatic rank, seeded diagnostics and prepared blocks" begin
    rng = MersenneTwister(123)
    z = randn(rng, 1, 30)
    Xs = [randn(rng, p, 1) * z + 0.04 * randn(rng, p, 30) for p in (6, 8, 10)]
    opts = (init_ranks = [1, 2, 3], n_rand_samples = 73, n_wedin_samples = 57,
        rand_percentile = 0.91, wedin_percentile = 0.07)
    m = ajive(Xs; opts..., rng = MersenneTwister(77))
    other = ajive(transpose.(Xs); opts..., orientation = :samples_by_features,
        joint_rank = nothing, rng = MersenneTwister(77))
    d = m.rank_diagnostics
    @test m.r == other.r == 1
    @test m.S * m.S' ≈ I
    @test length(m.common_svals) == minimum(opts.init_ranks)
    @test m.r + length(m.dropped_joint) == count(>(d.combined_threshold), m.common_svals .^ 2)
    @test d.combined_threshold == max(d.random_threshold, d.wedin_threshold)
    @test length(d.random_samples) == 73
    @test length(d.wedin_samples) == 57
    @test length(d.block_wedin_samples) == 3
    @test all(x -> length(x) == 57 && all(t -> 0 <= t <= 1, x), d.block_wedin_samples)
    @test d.random_threshold ≈ quantile(d.random_samples, 0.91)
    @test d.wedin_threshold ≈ quantile(d.wedin_samples, 0.07)
    @test d.wedin_samples ≈ 3 .- sum(x -> x .^ 2, d.block_wedin_samples)
    @test d.random_samples == BigRiverEssence._ajive_random_direction_samples(
        30, opts.init_ranks; n_samples = 73, rng = MersenneTwister(77))
    @test d.block_wedin_samples == other.rank_diagnostics.block_wedin_samples
    @test d.random_samples == other.rank_diagnostics.random_samples
    for b in eachindex(Xs)
        @test m.means[b] ≈ vec(mean(Xs[b], dims = 2))
        @test Xs[b] ≈ (m.J[b] + m.I[b] + m.E[b]) .+ m.means[b]
        @test m.J[b] ≈ m.U[b] * m.S
        @test m.I[b] ≈ m.Wi[b] * m.Si[b]
        @test norm(m.S * m.Si[b]') < tol_ord
        @test m.J[b] ≈ other.J[b]
    end
end

@testset "AJIVE exact joint signal and strict random bound" begin
    passes = BigRiverEssence._ajive_passes_bounds
    @test passes(prevfloat(2.0), 1.9, 2.0, 2)
    @test !passes(2.0, 2.0, 2.0, 2)
    @test !passes(1.8, 1.7, 1.8, 2)
    @test !passes(2.0 - 1e-10, 1.9, 2.0, 2)
    d = make_ajive_data()
    for shift in (0, 1, 9)
        perm = circshift(1:size(d.X1, 2), shift)
        m = ajive([d.X1[:, perm], d.X2[:, perm]]; init_ranks = [4, 4], center = false,
            n_rand_samples = 50, n_wedin_samples = 50, rng = MersenneTwister(77))
        @test m.r == d.r
        @test isempty(m.dropped_joint)
        @test m.rank_diagnostics.wedin_threshold ≈ 2
        @test m.S' * m.S ≈ d.S[:, perm]' * d.S[:, perm]
    end
end

@testset "AJIVE Wedin scale invariance" begin
    X = zeros(2, 32)
    X[1, 1] = 1
    X[2, 3] = 0.1
    Y = copy(X)
    Y[1, 1:2] = [0.8, 0.6]
    for scale in (1.0, 1e-20)
        m = ajive([scale * X, Y]; init_ranks = [1, 1], center = false,
            n_rand_samples = 50, n_wedin_samples = 50, rng = MersenneTwister(25))
        @test m.common_svals .^ 2 ≈ [1.8]
        @test m.rank_diagnostics.wedin_threshold ≈ 1.98
        @test m.r == 0
    end
end

@testset "AJIVE validation and fixed-rank bypass preserve the RNG" begin
    rng = MersenneTwister(42)
    X = Matrix(Diagonal([3.0, 2.0, 1.0]))
    for blocks in ([X, X], [hcat(X, X), hcat(X, X)], [vcat(X, X), vcat(X, X)])
        @test_throws ArgumentError ajive(blocks; init_ranks = [2, 2], center = false, rng = rng)
        m = ajive(blocks; init_ranks = [2, 2], joint_rank = 1, center = false, rng = rng)
        @test m.rank_diagnostics === nothing
        @test m.r + length(m.dropped_joint) == 1
    end
    for opts in ((n_wedin_samples = 0,), (wedin_percentile = 1.0,),
                 (n_rand_samples = -1,), (rand_percentile = 0.0,))
        @test_throws ArgumentError ajive([X, X]; init_ranks = [1, 1], opts..., rng = rng)
    end
    @test rand(rng) == rand(MersenneTwister(42))
end

@testset "AJIVE identifiability and rank deficiency" begin
    X = zeros(2, 8)
    X[1, 1] = 1
    _, dropped = BigRiverEssence._ajive_check_identifiability([X, X],
        Matrix(X[1:1, :]'), [0.5, 1.0])
    @test dropped == [1]  # equality fails the strict check
    opts = (init_ranks = [1, 1], center = false, joint_rank = 1)
    # Distinct leading directions with dot product 0.2 give a unique
    # bisector. Its projection has norm sqrt(0.6), below the cutoff 0.95.
    A = copy(X)
    A[2, 3] = 0.9
    Y = zeros(2, 8)
    Y[1, 1:2] = [0.2, sqrt(0.96)]
    Y[2, 4] = 0.9
    m = ajive([A, Y]; opts...)
    @test m.dropped_joint == [1]
    @test m.r == 0
    unchecked = ajive([A, Y]; opts..., check_joint_identifiability = false)
    @test unchecked.r == 1
    @test isempty(unchecked.dropped_joint)
    @test_throws ArgumentError ajive([X, X]; opts..., indiv_ranks = [1, 1])
    joint = ajive([X, X]; opts..., indiv_ranks = [0, 0])
    @test joint.ri == [0, 0]
    @test size(joint.Si[1]) == (0, 8)
    @test size(joint.Wi[1]) == (2, 0)
    mixed = ajive([A, X]; opts..., indiv_ranks = [1, 0])
    @test mixed.ri == [1, 0]
    @test mixed.I[1] ≈ A - X
    @test norm(mixed.S * mixed.Si[1]') < tol_ord
    Z = vcat(X, X)
    @test_throws ArgumentError ajive([Z, Z]; init_ranks = [2, 2], center = false, joint_rank = 1)
    @test_throws ArgumentError ajive([X, X]; opts..., indiv_ranks = [1])
    @test_throws ArgumentError ajive([X, X]; opts..., indiv_ranks = [-1, 0])
    @test_throws ArgumentError ajive([X, X]; init_ranks = [1, 1], joint_rank = :invalid)

    # A tie at the initial rank gives a midpoint equal to both singular values.
    tied = Matrix{Float64}(I, 3, 3)
    m = ajive([tied, tied]; init_ranks = [1, 1], center = false, joint_rank = 0)
    @test m.thresholds == [1.0, 1.0]
    @test m.ri == [0, 0]
end

@testset "AJIVE preprocessing edge cases" begin
    X = Diagonal([3.0, 2.0, 1.0])
    m = ajive([X, X]; init_ranks = [1, 1], joint_rank = 1)
    @test (m.J[1] + m.I[1] + m.E[1]) .+ m.means[1] ≈ Matrix(X)
    @test X == Diagonal([3.0, 2.0, 1.0])
    for value in (NaN, Inf, -Inf, 0.0, 0.1)
        C = fill(value, 4, 10)
        @test_throws ArgumentError ajive([C, C]; init_ranks = [1, 1], joint_rank = 1)
    end
    huge = [1.2e308 0.0; 0.0 9e307]
    m = ajive([huge, huge]; init_ranks = [1, 1], center = false, joint_rank = 1)
    @test m.thresholds[1] ≈ 1.05e308
    @test m.r == 1
end

@testset "AJIVE recovers known multiblock score spaces" begin
    # Include disjoint blocks, mixed ranks, a joint-only block, and pure joint data.
    for (r, ri, centered) in ((0, [2, 3], true), (2, [1, 2, 3], true),
                              (1, [0, 1, 2, 1], false), (2, [0, 0], true))
        features = 8 .+ 2 .* eachindex(ri)
        d = ajive_fixture(MersenneTwister(2026), 40, features, r, ri; centered = centered)
        offsets = [centered ? collect(1.0:p) : zeros(p) for p in features]
        Xs = [X .+ μ for (X, μ) in zip(d.Xs, offsets)]
        m = ajive(Xs; init_ranks = d.init_ranks, center = centered,
            n_rand_samples = 64, n_wedin_samples = 64, rng = MersenneTwister(7))
        @test m.r == r
        @test m.ri == ri
        @test isempty(m.dropped_joint)
        @test norm(m.S' * m.S - d.S' * d.S) < tol_ord
        @test m.S * m.S' ≈ I
        for b in eachindex(Xs)
            @test norm(m.means[b] - offsets[b]) < tol_ord
            @test norm(m.J[b] - d.J[b]) < tol_ord
            @test norm(m.I[b] - d.I[b]) < tol_ord
            @test norm(m.E[b]) < tol_ord
            @test norm(m.Si[b]' * m.Si[b] - d.Si[b]' * d.Si[b]) < tol_ord
            @test norm(m.S * m.Si[b]') < tol_ord
            @test m.Si[b] * m.Si[b]' ≈ I
        end
    end
end

@testset "AJIVE noisy subspaces and paired sample permutations" begin
    d = ajive_fixture(MersenneTwister(32), 40, [10, 14], 2, [1, 3]; noise = 0.05)
    opts = (init_ranks = d.init_ranks, n_rand_samples = 64, n_wedin_samples = 64)
    m = ajive(d.Xs; opts..., rng = MersenneTwister(9))
    @test m.r == d.r
    @test m.ri == d.ri
    # Singular values of the cross-product are cosines of principal angles.
    @test minimum(svdvals(m.S * d.S')) > cosd(5)
    bases = [svd(X).V[:, 1:q] for (X, q) in zip(d.Xs, d.init_ranks)]
    @test m.common_svals .^ 2 ≈ 1 .+ svdvals(bases[1]' * bases[2])

    perm = randperm(MersenneTwister(40), 40)
    reordered = ajive([X[:, perm] for X in d.Xs]; opts..., rng = MersenneTwister(9))
    @test reordered.r == m.r
    @test reordered.ri == m.ri
    @test reordered.S' * reordered.S ≈ m.S[:, perm]' * m.S[:, perm]
    for b in eachindex(d.Xs)
        @test norm(d.E[b]) ≈ 0.05 * norm(d.J[b] + d.I[b])
        @test norm(vec(mean(d.Xs[b], dims = 2))) < tol_ord
        @test minimum(svdvals(m.Si[b] * d.Si[b]')) > cosd(5)
        @test reordered.J[b] ≈ m.J[b][:, perm]
        @test reordered.I[b] ≈ m.I[b][:, perm]
        @test reordered.E[b] ≈ m.E[b][:, perm]
    end
end

@testset "AJIVE separates partially shared variation from the common space" begin
    d = ajive_fixture(MersenneTwister(108), 36, [8, 10, 12], 1, [1, 2, 3]; partial = true)
    m = ajive(d.Xs; init_ranks = d.init_ranks, n_rand_samples = 64,
        n_wedin_samples = 64, rng = MersenneTwister(109))
    # The first direction occurs in all three blocks, the next in only two.
    @test m.common_svals .^ 2 ≈ [3, 2]
    @test m.r == 1
    @test m.ri == d.ri
    @test m.S' * m.S ≈ d.S' * d.S
    @test svdvals(m.Si[1] * m.Si[2]') ≈ [1.0]
    @test norm(m.Si[1] * m.Si[3]') < tol_ord
    for b in eachindex(d.Xs)
        @test m.J[b] ≈ d.J[b]
        @test m.I[b] ≈ d.I[b]
    end
end

@testset "AJIVE reference decomposition from mvlearn 0.5.0" begin
    dir = joinpath(@__DIR__, "Data", "AJIVE")
    reference(name) = readdlm(joinpath(dir, name * ".csv"), ',', Float64)
    X = reference("X")
    Xs = [X[:, cols] for cols in (1:6, 7:14, 15:24)]
    scores = reference("scores")
    for joint in (1, :auto)
        m = ajive(Xs; init_ranks = [2, 3, 4], joint_rank = joint,
            orientation = :samples_by_features, rng = MersenneTwister(77))
        @test m.r == 1
        @test m.ri == [1, 2, 3]
        @test m.thresholds ≈ vec(reference("thresholds")) atol = tol_ord
        @test m.S' * m.S ≈ scores * scores' atol = tol_ord
        for (name, blocks) in (("J", m.J), ("I", m.I), ("E", m.E))
            @test maximum(abs, vcat(blocks...)' - reference(name)) < tol_ord
        end
    end
end

using Test
using TNRKit
using TensorKit


@testset "ImpurityHOTRG_3D - Constructors" begin
    β = 0.25
    T = classical_ising_3D(Trivial, β)
    T1 = classical_ising_3D_impurity(β)
    T2 = classical_ising_3D_impurity(β; order = 2)

    @test keys(ImpurityHOTRG_3D(T, T1).T_imp) == Set([(1, 0)])
    @test keys(ImpurityHOTRG_3D(T, [T1, T2, T1]).T_imp) == Set([(1, 0), (2, 0), (3, 0)])
    @test keys(ImpurityHOTRG_3D(T, Dict((1, 0) => T1, (0, 1) => T1, (1, 1) => T2)).T_imp) == Set([(1, 0), (0, 1), (1, 1)])
    @test keys(ImpurityHOTRG_3D(T, T1, T1, T2).T_imp) == Set([(1, 0), (0, 1), (1, 1)])

    # σ² = 1, so the second order impurity is the pure tensor
    @test T2 ≈ T

    # Invalid input
    @test_throws ArgumentError ImpurityHOTRG_3D(T, Dict{NTuple{2, Int}, typeof(T)}())   # no impurities
    @test_throws ArgumentError ImpurityHOTRG_3D(T, Dict((0, 0) => T1))                  # (0, 0) is reserved
    @test_throws ArgumentError ImpurityHOTRG_3D(T, Dict((1, 0) => T1, (3, 0) => T1))    # (2, 0) missing
    @test_throws ArgumentError ImpurityHOTRG_3D(T, Dict((1, 0) => T1, (1, 1) => T1))    # (0, 1) missing
    @test_throws ArgumentError ImpurityHOTRG_3D(T, Dict((-1, 1) => T1))                 # negative order
    T_wrong = TensorMap(randn(3, 3, 3, 3, 3, 3), ℂ^3 ⊗ ℂ^3 ← ℂ^3 ⊗ ℂ^3 ⊗ ℂ^3 ⊗ ℂ^3)
    @test_throws ArgumentError ImpurityHOTRG_3D(T_wrong, T1)                            # different spaces
    @test_throws MethodError ImpurityHOTRG_3D(classical_ising(Trivial), classical_ising_impurity()) # 2D tensors
end


@testset "ImpurityHOTRG_3D - Pure tensor is coarse-grained as in HOTRG_3D" begin
    β = 0.22
    T = classical_ising_3D(Trivial, β)
    data_imp = run!(ImpurityHOTRG_3D(T, classical_ising_3D_impurity(β)), truncrank(4), maxiter(6); verbosity = 0)
    data_pure = run!(HOTRG_3D(T), truncrank(4), maxiter(6); verbosity = 0)

    @test getindex.(data_imp, 1) ≈ data_pure rtol = 1.0e-6
end

@testset "ImpurityHOTRG_3D - Identity impurity" begin
    # With A = 1 every moment ⟨Aᵏ⟩ is exactly 1
    β = 0.22
    T = classical_ising_3D(Trivial, β)
    data = run!(ImpurityHOTRG_3D(T, [T, T, T]), truncrank(4), maxiter(6); verbosity = 0)

    for k in 1:3
        @test impurity_moment(data, k) ≈ 1.0 rtol = 1.0e-6
    end
end

@testset "ImpurityHOTRG_3D - Single species vs legacy second order" begin
    β = 0.25
    T = classical_ising_3D(Trivial, β)
    T1 = classical_ising_3D_impurity(β)
    T2 = classical_ising_3D_impurity(β; order = 2)

    data_legacy = run!(ImpurityHOTRG_3D(T, T1, T1, T2), truncrank(4), maxiter(8); verbosity = 0)
    data_single = run!(ImpurityHOTRG_3D(T, [T1, T2]), truncrank(4), maxiter(8); verbosity = 0)

    @test impurity_moment(data_legacy, (1, 1)) ≈ impurity_moment(data_single, 2) rtol = 1.0e-6
    @test getindex.(data_legacy, 1) ≈ getindex.(data_single, 1)
end

@testset "ImpurityHOTRG_3D - Magnetisation" begin
    # ising_βc_3D ≈ 0.2217
    T_imps(β) = [classical_ising_3D_impurity(β; order = k) for k in 1:4]

    # High temperature: ⟨m²⟩ → 0 and Binder ratio ⟨m⁴⟩ / ⟨m²⟩² → 3 (Gaussian)
    β = 0.18
    data = run!(ImpurityHOTRG_3D(classical_ising_3D(Trivial, β), T_imps(β)), truncrank(4), maxiter(12); verbosity = 0)
    @test abs(impurity_moment(data, 1)) < 1.0e-6
    @test impurity_moment(data, 2) < 1.0e-6
    @test binder_ratio(data) ≈ 3.0 rtol = 1.0e-3

    # Low temperature: ⟨m²⟩ → m₀² > 0 and Binder ratio → 1
    β = 0.3
    data = run!(ImpurityHOTRG_3D(classical_ising_3D(Trivial, β), T_imps(β)), truncrank(4), maxiter(12); verbosity = 0)
    # ℤ₂ symmetric, but with Trivial spaces the truncation of the (degenerate) ordered phase breaks it slightly
    @test abs(impurity_moment(data, 1)) < 1.0e-4
    @test 0.6 < impurity_moment(data, 2) < 1.0
    @test binder_ratio(data) ≈ 1.0 rtol = 1.0e-3
end

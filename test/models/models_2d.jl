using Test
using TNRKit
using TensorKit
using TensorKitSectors

# Pre-computed anisotropic Ising critical values for testing (Jx=1, Jy=0.5)
const ising_aniso_βc_1_05 = 0.6093778634360062
const f_onsager_aniso_1_05 = -1.5741477440817498

model_temp_answer_string_2d = [
    (classical_ising(Trivial), ising_βc, f_onsager, "2D Ising model with no symmetry"),
    (classical_ising(), ising_βc, f_onsager, "2D Ising model with ℤ₂ symmetry"),
    (classical_ising(ising_aniso_βc_1_05; Jx = 1.0, Jy = 0.5), ising_aniso_βc_1_05, f_onsager_aniso_1_05, "2D anisotropic Ising model Jx=1,Jy=0.5 with ℤ₂ symmetry"),
    (classical_ising(Trivial, ising_aniso_βc_1_05; Jx = 1.0, Jy = 0.5), ising_aniso_βc_1_05, f_onsager_aniso_1_05, "2D anisotropic Ising model Jx=1,Jy=0.5 with no symmetry"),
    (classical_ising_plaquette(), ising_βc, 2 * f_onsager, "2D Ising model in the plaquette basis"),
    (classical_ising_plaquette(ising_βc; Jx = -1.0, Jy = -1.0), ising_βc, 2 * f_onsager, "2D antiferromagnetic Ising model in the plaquette basis"),
    (classical_ising_plaquette(ising_aniso_βc_1_05; Jx = 1.0, Jy = 0.5), ising_aniso_βc_1_05, 2 * f_onsager_aniso_1_05, "2D anisotropic Ising model Jx=1,Jy=0.5 in the plaquette basis"),
    (gross_neveu_start(0, 0, 0), 1.0, -1.4515448845652446, "Gross-Neveu model"),
    (classical_clock(Trivial, 3, 2.0 * log(√3 + 1) / 3), 2.0 * log(√3 + 1) / 3, -4.17924244901635, "3-state clock model with no symmetry"), # This is an approximation!
    (classical_clock(Z3Irrep, 3, 2.0 * log(√3 + 1) / 3), 2.0 * log(√3 + 1) / 3, -4.17924244901635, "3-state clock model with ℤ₃ symmetry"), # This is an approximation!
    (classical_clock(D3Irrep, 3, 2.0 * log(√3 + 1) / 3), 2.0 * log(√3 + 1) / 3, -4.17924244901635, "3-state clock model with D₃ symmetry"), # This is an approximation!
    (classical_clock(Trivial, 4, log(√2 + 1)), log(√2 + 1), 2 * f_onsager, "4-state clock model with no symmetry"), # It can be proved that 4-state clock model is equivalent to two layers of Ising model.
    (classical_clock(Z4Irrep, 4, log(√2 + 1)), log(√2 + 1), 2 * f_onsager, "4-state clock model with ℤ₄ symmetry"),
    (classical_clock(D4Irrep, 4, log(√2 + 1)), log(√2 + 1), 2 * f_onsager, "4-state clock model with D₄ symmetry"),
    (classical_potts(Trivial, 3), potts_βc(3), -4.119552029995684, "Potts model with no symmetry"), # This is an approximation!
    (classical_potts(3), potts_βc(3), -4.119552029995684, "Potts model with ℤ₃ symmetry"), # This is an approximation!
    # (classical_XY(U1Irrep, 0.89351, 6), 0.89351, -1.0251, "Classical XY model with U(1) symmetry"), # This is an approximation!
    # (classical_XY(CU1Irrep, 0.89351, 6), 0.89351, -1.0251, "Classical XY model with CU(1) symmetry"), # This is an approximation!
]

for (model, temp, answer, description) in model_temp_answer_string_2d
    @testset "$(description)" begin
        scheme = TRG(model)
        data = run!(scheme, truncrank(16), maxiter(25))
        @test free_energy(data, temp) ≈ answer rtol = 1.0e-3
    end
end

# Tests for anisotropic Ising helper functions
@testset "Anisotropic Ising helpers" begin
    # Critical condition: sinh(2βc Jx) · sinh(2βc Jy) = 1, and βc scaling
    for (Jx, Jy) in [(1.0, 1.0), (1.0, 0.5), (1.0, 0.3), (2.0, 2.0)]
        βc = ising_anisotropic_βc(Jx, Jy)
        @test sinh(2 * Float64(βc) * Jx) * sinh(2 * Float64(βc) * Jy) ≈ 1.0 rtol = 1.0e-14
        if Jx == Jy
            @test Float64(βc) ≈ Float64(ising_βc) / Jx  # βc scales as 1/J
        end
    end

    # Free energy scaling: f(β, J, J) = J · f_iso(β·J)
    for (β, J) in [(Float64(ising_βc), 1.0), (0.5, 2.0), (0.3, 1.5)]
        βc = ising_anisotropic_βc(J, J)
        f_J = f_onsager_anisotropic(β, J, J)
        f_Jc = f_onsager_anisotropic(βc, J, J)
        f_1 = f_onsager_anisotropic(β * J, 1.0, 1.0)
        @test f_J ≈ J * f_1 rtol = 1.0e-6
        @test f_Jc ≈ J * Float64(f_onsager) rtol = 1.0e-6
    end

    # Jy→0 limit: f should approach the 1D Ising result
    β = 0.5
    f_1d = -(log(2.0) + log(cosh(β))) / β
    @test f_onsager_anisotropic(β, 1.0, 1.0e-10) ≈ f_1d rtol = 1.0e-6
end

# Exact internal energy per spin of the isotropic Ising model, u(β) = d(βf)/dβ, by a central finite difference
function onsager_internal_energy(β; δ = 1.0e-5)
    βf(b) = b * f_onsager_anisotropic(b, 1.0, 1.0)
    return (βf(β + δ) - βf(β - δ)) / (2δ)
end

# Ising model in the plaquette (spin) basis
@testset "Ising plaquette - Tensor" begin
    β = 0.4
    # Ising is a sixteen-vertex model in the spin basis
    @test convert(Array, classical_ising_plaquette(β)) ≈ convert(Array, sixteenvertex(Trivial; a = exp(4β), b = exp(-4β), c = 1.0, d = 1.0, e = 1.0, f = 1.0, g = 1.0, h = 1.0))
    # The antiferromagnet is real and non-negative
    t_af = convert(Array, classical_ising_plaquette(β; Jx = -1.0, Jy = -0.5))
    @test eltype(t_af) <: Real
    @test all(≥(0), t_af)
    # Order 0 gives the pure tensor
    @test classical_ising_plaquette_impurity(β; order = 0) ≈ classical_ising_plaquette(β)
    @test classical_ising_plaquette_impurity(β; order = 0, staggered = true) ≈ classical_ising_plaquette(β)
    @test classical_ising_plaquette_energy_impurity(β; order = 0, Jx = -1.0) ≈ classical_ising_plaquette(β; Jx = -1.0)
    @test classical_potts_plaquette_energy_impurity(3, β; order = 0) ≈ classical_potts(Trivial, 3, β)
    # Invalid input
    @test_throws ArgumentError classical_ising_plaquette_impurity(β; order = -1)
    @test_throws ArgumentError classical_ising_plaquette_energy_impurity(β; order = -1)
    @test_throws ArgumentError classical_potts_plaquette_energy_impurity(3, β; order = -1)
end

@testset "Ising plaquette - Magnetisation" begin
    impurities(β; kwargs...) = [classical_ising_plaquette_impurity(β; order = k, kwargs...) for k in 1:4]

    # High temperature: ⟨m⟩, ⟨m²⟩ -> 0, U4 -> 3
    β = 0.1
    data = run!(ImpurityHOTRG(classical_ising_plaquette(β), impurities(β)), truncrank(16), maxiter(20))
    @test impurity_moment(data, 1) ≈ 0.0 atol = 1.0e-6
    @test impurity_moment(data, 2) ≈ 0.0 atol = 1.0e-6
    @test binder_ratio(data) ≈ 3.0 rtol = 1.0e-5
    @test free_energy(getindex.(data, 1), β; scalefactor = 4.0, initial_size = 2.0) ≈ f_onsager_anisotropic(β, 1.0, 1.0) rtol = 1.0e-5

    # Low temperature: ⟨m²⟩, ⟨m⁴⟩ -> m₀², m₀⁴ (Yang), U4 -> 1
    β = 1.0
    m0 = (1 - sinh(2β)^-4)^(1 / 8)
    data = run!(ImpurityHOTRG(classical_ising_plaquette(β), impurities(β)), truncrank(16), maxiter(20))
    @test impurity_moment(data, 2) ≈ m0^2 rtol = 1.0e-6
    @test impurity_moment(data, 4) ≈ m0^4 rtol = 1.0e-6
    @test binder_ratio(data) ≈ 1.0 rtol = 1.0e-5

    # Antiferromagnet: staggered ⟨m_s²⟩ -> m₀², uniform ⟨m²⟩ -> 0
    T_af = classical_ising_plaquette(β; Jx = -1.0, Jy = -1.0)
    data = run!(ImpurityHOTRG(T_af, impurities(β; Jx = -1.0, Jy = -1.0, staggered = true)), truncrank(16), maxiter(20))
    @test impurity_moment(data, 2) ≈ m0^2 rtol = 1.0e-6
    @test impurity_moment(data, 4) ≈ m0^4 rtol = 1.0e-6
    data = run!(ImpurityHOTRG(T_af, impurities(β; Jx = -1.0, Jy = -1.0)), truncrank(16), maxiter(20))
    @test impurity_moment(data, 2) ≈ 0.0 atol = 1.0e-6
end

@testset "Ising plaquette - Energy (β = $β, J = $J)" for β in (0.3, 0.6), J in (1.0, -1.0)
    T = classical_ising_plaquette(β; Jx = J, Jy = J)
    T_imps = [classical_ising_plaquette_energy_impurity(β; Jx = J, Jy = J, order = k) for k in 1:2]
    data = run!(ImpurityHOTRG(T, T_imps), truncrank(16), maxiter(20))
    @test impurity_moment(data, 1) ≈ onsager_internal_energy(β) rtol = 1.0e-5
end

@testset "Potts plaquette - Energy" begin
    # q = 3 at βc: u = -(1 + 1/√q) by duality
    q = 3
    β = potts_βc(q)
    T_imps = [classical_potts_plaquette_energy_impurity(q, β; order = k) for k in 1:2]
    data = run!(ImpurityHOTRG(classical_potts(Trivial, q, β), T_imps), truncrank(16), maxiter(20))
    @test impurity_moment(data, 1) ≈ -(1 + 1 / sqrt(q)) rtol = 1.0e-2

    # q = 2 is Ising with β_Ising = β / 2 and E_Potts = (E_Ising - 2) / 2 per spin
    q = 2
    β = 0.6
    T_imps = [classical_potts_plaquette_energy_impurity(q, β; order = k) for k in 1:2]
    data = run!(ImpurityHOTRG(classical_potts(Trivial, q, β), T_imps), truncrank(16), maxiter(20))
    @test impurity_moment(data, 1) ≈ (onsager_internal_energy(β / 2) - 2) / 2 rtol = 1.0e-5
end

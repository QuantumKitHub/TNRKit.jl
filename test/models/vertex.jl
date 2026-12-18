using Test
using TNRKit
using TensorKit
using TensorKitSectors

model_temp_answer_string_vertex = [
    (sixvertex(Trivial), 1.0, 3 / 2 * log(3 / 4), "Six-vertex model with no symmetry"),
    (sixvertex(U1Irrep), 1.0, 3 / 2 * log(3 / 4), "Six-vertex model with U(1) symmetry"),
    (sixvertex(), 1.0, 3 / 2 * log(3 / 4), "Six-vertex model with CU(1) symmetry"),
    (eightvertex(Trivial), 1.0, -log(2), "Eight-vertex model with no symmetry"),
    (eightvertex(Z2Irrep), 1.0, -log(2), "Eight-vertex model with Z2 symmetry"),
    (eightvertex(D4Irrep), 1.0, -log(2), "Eight-vertex model with D4 symmetry"),
    (sixteenvertex(Trivial), 1.0, -2log(2), "Sixteen-vertex model with no symmetry"),
    (sixteenvertex(Z2Irrep), 1.0, -2log(2), "Sixteen-vertex model with Z2 symmetry"),
]

for (model, temp, answer, description) in model_temp_answer_string_vertex
    @testset "$(description)" begin
        scheme = TRG(model)
        data = run!(scheme, truncrank(16), maxiter(25))
        @test free_energy(data, temp) ≈ answer rtol = 1.0e-3
    end
end

# Add tests for cross-checking the different vertex models
@testset "Crosscheck" begin
    # 6 vertex models
    a, b, c = 1.0, 2.0, 3.0
    T6_triv = convert(Array, sixvertex(Trivial; a, b, c))
    T6_u1 = convert(Array, sixvertex(U1Irrep; a, b, c))
    T6_cu1 = convert(Array, sixvertex(CU1Irrep; a, b, c))

    atol = 1.0e-6
    @test T6_triv ≈ T6_u1 atol = atol
    @test T6_triv ≈ T6_cu1 atol = atol

    # 8 vertex models
    d = 4.0
    T8_triv = convert(Array, eightvertex(Trivial; a, b, c, d))
    T8_Z2 = convert(Array, eightvertex(Z2Irrep; a, b, c, d))
    T8_D4 = convert(Array, eightvertex(D4Irrep; a, b, c, d))
    @test T8_triv ≈ T8_Z2 atol = atol
    @test T8_triv ≈ T8_D4 atol = atol

    T8_triv_0 = convert(Array, eightvertex(Trivial; a, b, c, d = 0.0))
    @test T6_triv ≈ T8_triv_0 atol = atol

    # 16 vertex models (the Z2 tensor lives in the rotated basis (|+⟩ ± |-⟩)/√2)
    weights = (; a, b, c, d, e = 5.0, f = 6.0, g = 7.0, h = 8.0)
    H = TensorMap([1.0 1.0; 1.0 -1.0] / sqrt(2), ℂ^2, ℂ^2)
    T16 = (H ⊗ H) * sixteenvertex(Trivial; weights...) * (H ⊗ H)'
    @test convert(Array, T16) ≈ convert(Array, sixteenvertex(Z2Irrep; weights...)) atol = atol

    T16_triv_0 = convert(Array, sixteenvertex(Trivial; a, b, c, d, e = 0.0, f = 0.0, g = 0.0, h = 0.0))
    @test T8_triv ≈ T16_triv_0 atol = atol
end


# Weights of the sixteen-vertex model with a ↔ d, b ↔ c, e ↔ f, g ↔ h swapped (staggered polarisation)
swap_vertex_weights(w) = (a = w.d, b = w.c, c = w.b, d = w.a, e = w.f, f = w.e, g = w.h, h = w.g)

# Brute force on an Lx × Ly torus: Z and the moments ⟨P²⟩, ⟨P⁴⟩ of the total (staggered) x polarisation.
# h[x, y]: edge (x, y)–(x+1, y), v[x, y]: edge (x, y)–(x, y+1); site tensor t[W, S, N, E], index 1 ↔ σ = +1.
function vertex_torus_moments(w, Lx, Ly; staggered = false)
    t = convert(Array, sixteenvertex(Trivial; w...))
    idx(σ) = σ == 1 ? 1 : 2
    n = Lx * Ly
    Z = P2 = P4 = 0.0
    for c in 0:(2^(2n) - 1)
        σ = [iszero((c >> i) & 1) ? 1 : -1 for i in 0:(2n - 1)]
        h = reshape(σ[1:n], Lx, Ly)
        v = reshape(σ[(n + 1):end], Lx, Ly)
        W, P = 1.0, 0.0
        for x in 1:Lx, y in 1:Ly
            σW, σE = h[mod1(x - 1, Lx), y], h[x, y]
            σS, σN = v[x, mod1(y - 1, Ly)], v[x, y]
            W *= t[idx(σW), idx(σS), idx(σN), idx(σE)]
            P += staggered ? (-1)^(x + y) * (σE - σW) / 2 : (σW + σE) / 2
        end
        Z += W
        P2 += W * P^2
        P4 += W * P^4
    end
    return Z, P2 / Z, P4 / Z
end

# Impurities of the sixteen-vertex model
const vertex_weights_16 = (a = 0.7, b = 1.3, c = 0.4, d = 1.1, e = 0.25, f = 0.9, g = 0.55, h = 1.6)

@testset "Vertex impurities - Tensors" begin
    w = vertex_weights_16
    ws = swap_vertex_weights(w)
    @test vertex_polarization_impurity(; order = (0, 0), w...) ≈ sixteenvertex(Trivial; w...)
    @test vertex_polarization_impurity(; order = (0, 0), staggered = true, w...) ≈ sixteenvertex(Trivial; ws...)
    @test vertex_energy_impurity(; order = 0, w...) ≈ sixteenvertex(Trivial; w...)

    # Reversing the W, S or the N, E arrows turns the model into the swapped one
    t = convert(Array, sixteenvertex(Trivial; w...))
    ts = convert(Array, sixteenvertex(Trivial; ws...))
    t_WS = t[[2, 1], [2, 1], :, :]
    t_NE = t[:, :, [2, 1], [2, 1]]
    @test t_WS ≈ ts
    @test t_NE ≈ ts

    # ... and maps the staggered polarisation (σE - σW)/2 to the uniform one (σW + σE)/2
    σ = (1, -1)
    px_s = [(σ[e] - σ[w_]) / 2 for w_ in 1:2, s in 1:2, n in 1:2, e in 1:2]
    t_s1 = convert(Array, vertex_polarization_impurity(; order = (1, 0), staggered = true, w...))
    @test (t .* px_s)[[2, 1], [2, 1], :, :] ≈ t_s1
    @test (-t .* px_s)[:, :, [2, 1], [2, 1]] ≈ t_s1

    # Invalid input
    @test_throws ArgumentError vertex_polarization_impurity(; order = (-1, 0))
    @test_throws ArgumentError vertex_polarization_impurity(; order = (1, -2), staggered = true)
    @test_throws ArgumentError vertex_energy_impurity(; order = -1)
    @test_throws ArgumentError vertex_energy_impurity(; a = -1.0)
end

@testset "Vertex impurities - Staggered polarisation by brute force ($Lx × $Ly)" for (Lx, Ly) in ((2, 2),)
    w = vertex_weights_16
    Z, P2, P4 = vertex_torus_moments(w, Lx, Ly; staggered = true)
    Zs, P2s, P4s = vertex_torus_moments(swap_vertex_weights(w), Lx, Ly)
    @test Z ≈ Zs rtol = 1.0e-7
    @test P2 ≈ P2s rtol = 1.0e-7
    @test P4 ≈ P4s rtol = 1.0e-7
end

@testset "Vertex impurities - Free energy of the swapped model" for w in (
        vertex_weights_16, (a = 1.0, b = 1.0, c = 3.0, d = 0.0, e = 0.0, f = 0.0, g = 0.0, h = 0.0),
    )
    f = free_energy(run!(TRG(sixteenvertex(Trivial; w...)), truncrank(16), maxiter(25)), 1.0)
    fs = free_energy(run!(TRG(sixteenvertex(Trivial; swap_vertex_weights(w)...)), truncrank(16), maxiter(25)), 1.0)
    @test f ≈ fs rtol = 1.0e-7
end

@testset "Vertex impurities - Ferroelectric six-vertex model" begin
    # Δ = (a² + b² - c²) / 2ab > 1: frozen, |p_x| = |p_y| = 1
    w = (a = 1.0, b = 0.3, c = 0.3, d = 0.0, e = 0.0, f = 0.0, g = 0.0, h = 0.0)
    T_imps = Dict((nx, ny) => vertex_polarization_impurity(; order = (nx, ny), w...) for nx in 0:2, ny in 0:2 if (nx, ny) != (0, 0))
    data = run!(ImpurityHOTRG(sixteenvertex(Trivial; w...), T_imps), truncrank(16), maxiter(20))
    @test impurity_moment(data, (2, 0)) ≈ 1.0 rtol = 1.0e-6
    @test impurity_moment(data, (0, 2)) ≈ 1.0 rtol = 1.0e-6
    @test impurity_moment(data, (1, 1)) ≈ 1.0 rtol = 1.0e-6
end

@testset "Vertex impurities - Antiferroelectric F-model" begin
    # Δ = (2 - c²) / 2 < -1: staggered polarisation P₀ = ∏ tanh²(nλ), cosh λ = -Δ (Baxter)
    w = (a = 1.0, b = 1.0, c = 3.0, d = 0.0, e = 0.0, f = 0.0, g = 0.0, h = 0.0)
    Δ = (2 - w.c^2) / 2
    P0 = prod(tanh(n * acosh(-Δ))^2 for n in 1:100)

    T = vertex_polarization_impurity(; order = (0, 0), staggered = true, w...)
    T_imps = [vertex_polarization_impurity(; order = (k, 0), staggered = true, w...) for k in 1:4]
    data = run!(ImpurityHOTRG(T, T_imps), truncrank(16), maxiter(20))
    @test impurity_moment(data, 2) ≈ P0^2 rtol = 3.0e-3
    @test binder_ratio(data) ≈ 1.0 rtol = 1.0e-6

    # No uniform polarisation
    T_imps = [vertex_polarization_impurity(; order = (k, 0), w...) for k in 1:2]
    data = run!(ImpurityHOTRG(sixteenvertex(Trivial; w...), T_imps), truncrank(16), maxiter(20))
    @test impurity_moment(data, 2) ≈ 0.0 atol = 1.0e-10
end
@testset "Vertex impurities - Energy of the Ising model" begin
    # The Ising model is a sixteen-vertex model in the spin basis (see `classical_ising_plaquette`)
    # with a = e^{4β}, b = e^{-4β} and all other weights 1, so ⟨ε⟩ / β is the energy per tensor (two spins)
    β = 0.3
    w = (a = exp(4β), b = exp(-4β), c = 1.0, d = 1.0, e = 1.0, f = 1.0, g = 1.0, h = 1.0)
    T_imps = [vertex_energy_impurity(; order = k, w...) for k in 1:2]
    data = run!(ImpurityHOTRG(sixteenvertex(Trivial; w...), T_imps), truncrank(16), maxiter(20))

    # Exact internal energy per spin, u(β) = d(βf)/dβ, by a central finite difference of the Onsager free energy
    δ = 1.0e-5
    βf(b) = b * f_onsager_anisotropic(b, 1.0, 1.0)
    u = (βf(β + δ) - βf(β - δ)) / (2δ)
    @test impurity_moment(data, 1) / β ≈ 2u rtol = 1.0e-5
end

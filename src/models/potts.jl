"""
    weyl_heisenberg_matrices(dimension [, eltype])

the Weyl-Heisenberg matrices according to [Wikipedia](https://en.wikipedia.org/wiki/Generalizations_of_Pauli_matrices#Sylvester's_generalized_Pauli_matrices_(non-Hermitian)).
"""
function weyl_heisenberg_matrices(q::Int, elt::Type{<:Number} = ComplexF64)
    U = zeros(elt, q, q) # clock matrix
    V = zeros(elt, q, q) # shift matrix
    W = zeros(elt, q, q) # DFT
    ω = cis(2 * pi / q)

    for row in 1:q
        U[row, row] = ω^(row - 1)
        V[row, mod1(row - 1, q)] = one(elt)
        for col in 1:q
            W[row, col] = ω^((row - 1) * (col - 1))
        end
    end
    return U, V, W / elt(sqrt(q))
end

function potts_tensor(q::Int, β::Real; T::Type{<:Number} = Float64)
    A_potts = zeros(T, q, q, q, q)
    for i in 1:q, j in 1:q, k in 1:q, l in 1:q
        E = -(Int(i == j) + Int(j == l) + Int(k == l) + Int(k == i))
        A_potts[i, j, k, l] = exp(-β * E)
    end
    P = ℂ^q
    return TensorMap(A_potts, P ⊗ P ← P ⊗ P)
end

"""
$(SIGNATURES)

returns the inverse critical temperature for the classical q-state Potts model on a 2D square lattice.

See also: [`classical_potts`](@ref).
"""
potts_βc(q) = log(1.0 + sqrt(q))

"""
    classical_potts(q::Int, β::Real; kwargs...)
    classical_potts(::Type{Trivial}, q::Int, β::Float64; kwargs...)
    classical_potts(::Type{ZNIrrep{N}}, q::Int, β::Float64; kwargs...) where {N}

Constructs the partition function tensor for the classical Potts model with `q` states
and a given inverse temperature `β`.

Compatible with no symmetry or with explicit ℤq symmetry on each of its spaces.
Defaults to ℤq symmetry if the symmetry type is not provided.

# Examples
```julia
    classical_potts(3) # Default has Z₃ symmetry and uses `potts_βc(3)` as the inverse temperature.
    classical_potts(Z3Irrep, 3, 0.5) # Custom inverse temperature with explicit ℤ₃ symmetry.
```

!!! info
    When studying this model with impurities, the tensor without symmetry should be constructed, as the impurity breaks the ℤq symmetry.

See also: [`potts_βc`](@ref).
"""
function classical_potts(q::Int, β::Real; kwargs...)
    return classical_potts(ZNIrrep{q}, q, β; kwargs...)
end
classical_potts(::Type{Trivial}, q::Int64; kwargs...) = classical_potts(Trivial, q, potts_βc(q); kwargs...)
classical_potts(q::Int; kwargs...) = classical_potts(q, potts_βc(q); kwargs...)
function classical_potts(::Type{Trivial}, q::Int, β::Real; T::Type{<:Number} = Float64)
    return potts_tensor(q, β; T = T)
end
function classical_potts(::Type{ZNIrrep{N}}, q::Int64, β::Real; T::Type{<:Number} = Float64) where {N}
    @assert N == q "number of irreps must match the number of states"
    A = potts_tensor(q, β; T = T)

    _, _, W = weyl_heisenberg_matrices(q, complex(T))
    P = TensorMap(W, ℂ^q ← ℂ^q)
    Udat = reshape(((P' ⊗ P') * A * (P ⊗ P)).data, (q, q, q, q))
    Vp = Vect[ZNIrrep{q}](sector => 1 for sector in 0:(q - 1))
    A_potts = TensorMap(Udat, Vp ⊗ Vp ← Vp ⊗ Vp)
    return T <: Real ? real(A_potts) : A_potts
end

"""
    classical_potts_impurity(q::Int64, β::Real, k1::Int64 = 1, k2::Int64 = 1; T::Type{<:Number} = Float64)
    classical_potts_impurity(q::Int64, k1::Int64, k2::Int64; T::Type{<:Number} = Float64)
    classical_potts_impurity(q::Int64; T::Type{<:Number} = Float64)

Constructs the partition function tensor for a Potts model with `q` states
and a given inverse temperature `β` with impurities in sectors `k1` and `k2`.

The impurity breaks the ℤq symmetry, but the impurity sectors match the symmetry sectors of the model.

The tensor corresponds to the impurity ``m^{k_1} (m^*)^{k_2}`` with ``m = e^{2πiσ/q}`` on this site, where `k1 = k2` (e.g. `(0, 0)`) gives the pure tensor.
This makes it suitable to compute moments of order `(a, b)` with [`ImpurityHOTRG`](@ref), e.g. for the Binder ratio:
```julia
    T = classical_potts_impurity(q, β, 0, 0) # pure tensor in the same basis as the impurity tensors
    T_imps = Dict((a, b) => classical_potts_impurity(q, β, a, b) for a in 0:2, b in 0:2 if (a, b) != (0, 0))
    scheme = ImpurityHOTRG(T, T_imps)
    data = run!(scheme, truncrank(16), maxiter(25))
    U4 = binder_ratio(data; conjugate = true)
```
!!! warning
    The pure tensor [`classical_potts`](@ref) is in a different basis, so use `classical_potts_impurity(q, β, 0, 0)` as the pure tensor for impurity methods.

# Examples
```julia
    classical_potts_impurity(3) # Default inverse temperature is `potts_βc(3)`
    classical_potts_impurity(3, 1, 2) # Custom inverse temperature and impurity sectors.
    classical_potts_impurity(3, 0.5, 2, 3) # Custom inverse temperature and impurity sectors.
```

See also: [`classical_potts`](@ref), [`potts_βc`](@ref).
"""
function classical_potts_impurity(q::Int64, β::Real, k1::Int64 = 1, k2::Int64 = 1; kwargs...)
    return classical_potts_impurity(Trivial, q, β, k1, k2; kwargs...)
end
classical_potts_impurity(q::Int64, k1::Int64, k2::Int64; kwargs...) = classical_potts_impurity(q, potts_βc(q), k1, k2; kwargs...)
classical_potts_impurity(q::Int64; kwargs...) = classical_potts_impurity(q, potts_βc(q), 1, 1; kwargs...)
function classical_potts_impurity(::Type{Trivial}, q::Int64, β::Real, k1::Int64 = 1, k2::Int64 = 1; T::Type{<:Number} = Float64)
    bond_tensor = zeros(T, q, q)
    for i in 0:(q - 1)
        bond_tensor[i + 1, i + 1] = sqrt(exp(β) - 1 + q * (i == 0))
    end
    Vp = ℂ^q
    bond_tensor = TensorMap(bond_tensor, Vp ← Vp)

    core_tensor = zeros(T, q, q, q, q)
    for (i, j, k, l) in Iterators.product(0:(q - 1), 0:(q - 1), 0:(q - 1), 0:(q - 1))
        core_tensor[i + 1, j + 1, k + 1, l + 1] =
            mod(i + j - k - l + k1 - k2, q) == 0 ? 1 : 0
    end

    core_tensor = TensorMap(core_tensor, Vp ⊗ Vp ← Vp ⊗ Vp)

    @tensor t[-1 -2; -3 -4] := core_tensor[1 2; 3 4] * bond_tensor[-1; 1] * bond_tensor[-2; 2] * bond_tensor[3; -3] * bond_tensor[4; -4] * (1 / q)

    return t
end

"""
    classical_potts_plaquette_energy_impurity(q::Int64; kwargs...)
    classical_potts_plaquette_energy_impurity(q::Int64, β::Real; kwargs...)
    classical_potts_plaquette_energy_impurity(::Type{Trivial}, q::Int64, β::Real; T::Type{<:Number} = Float64, order::Integer = 1)

Constructs the partition function tensor `classical_potts(Trivial, q, β)` (in the spin basis) for the classical Potts model
with `q` states and a given inverse temperature `β` with the energy impurity ``e^{order}``.
Compatible with no symmetry. Defaults to `β = potts_βc(q)` if the inverse temperature is not provided.

That tensor is a plaquette tensor: its legs are the four corner spins ``σ_W, σ_S, σ_N, σ_E`` of a black
plaquette (the SW, SE, NW and NE corners, as drawn in [`classical_ising_plaquette`](@ref)) and its weight is
``e^{-βE}`` with ``E = -δ(σ_W, σ_S) - δ(σ_S, σ_E) - δ(σ_N, σ_E) - δ(σ_N, σ_W)``, the energy of the four bonds of the plaquette. Every spin is shared by two tensors, so the energy per spin is

```math
e = \\frac{E}{2} .
```

The insertion is symmetric over the four bonds, and every entry of the tensor is multiplied by ``e^{order}``.
Every bond is in exactly one tensor, so [`ImpurityHOTRG`](@ref) gives the moments of the energy per spin.
The order `0` gives the pure tensor.

!!! warning
    Use `classical_potts(Trivial, q, β)` as the pure tensor, not [`classical_potts_impurity`](@ref), which is in a different basis.

# Examples
```julia
    q = 3
    β = potts_βc(q)
    T = classical_potts(Trivial, q, β)
    T_imps = [classical_potts_plaquette_energy_impurity(q, β; order = k) for k in 1:2]
    data = run!(ImpurityHOTRG(T, T_imps), truncrank(16), maxiter(10))
    u = impurity_moment(data, 1) # internal energy per spin, -(1 + 1/√q) at βc
```

See also: [`classical_potts`](@ref), [`classical_ising_plaquette_energy_impurity`](@ref).
"""
function classical_potts_plaquette_energy_impurity(q::Int64, β::Real; kwargs...)
    return classical_potts_plaquette_energy_impurity(Trivial, q, β; kwargs...)
end
classical_potts_plaquette_energy_impurity(q::Int64; kwargs...) = classical_potts_plaquette_energy_impurity(q, potts_βc(q); kwargs...)
function classical_potts_plaquette_energy_impurity(::Type{Trivial}, q::Int64, β::Real; T::Type{<:Number} = Float64, order::Integer = 1)
    order ≥ 0 || throw(ArgumentError("The order of the impurity must be non-negative"))
    t = zeros(T, q, q, q, q)
    for i in 1:q, j in 1:q, k in 1:q, l in 1:q
        # same energy as in TNRKit's `potts_tensor`: the four bonds around the plaquette
        E = -(Int(i == j) + Int(j == l) + Int(k == l) + Int(k == i))
        # per spin: two spins per tensor
        t[i, j, k, l] = exp(-β * E) * (E / 2)^order
    end
    return TensorMap(t, ℂ^q ⊗ ℂ^q ← ℂ^q ⊗ ℂ^q)
end

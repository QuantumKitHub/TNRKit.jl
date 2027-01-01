"""
    classical_ising_plaquette(; kwargs...)
    classical_ising_plaquette(β::Real; kwargs...)
    classical_ising_plaquette(::Type{Trivial}; kwargs...)
    classical_ising_plaquette(::Type{Trivial}, β::Real; T::Type{<:Number} = Float64, h = 0.0, Jx = 1.0, Jy = 1.0, f = (σ_SW, σ_SE, σ_NW, σ_NE) -> 1)

Constructs the partition function tensor for the classical Ising model on a 2D square lattice in the plaquette (spin) basis:
one tensor per black plaquette of a checkerboard, with the four corner spins as legs,

    W = σ_SW,  S = σ_SE,  N = σ_NW,  E = σ_NE   (index 1 → σ = +1, index 2 → σ = -1)

for the legs `(1, 2, 3, 4)` of `T[1 2; 3 4]`.

# Lattice
```
   checkerboard: ● spins, ▓ black plaquettes (one tensor each)

   ●─────●─────●─────●─────●
   │ ▓▓▓ │     │ ▓▓▓ │     │
   ●─────●─────●─────●─────●
   │     │ ▓▓▓ │     │ ▓▓▓ │
   ●─────●─────●─────●─────●
   │ ▓▓▓ │     │ ▓▓▓ │     │
   ●─────●─────●─────●─────●

   one tensor T[1 2; 3 4]                   tensor network (rotated by 45°)

     σ_NW ────Jx──── σ_NE                                3
      (3)             (4)                                │
       │    ▓▓▓▓▓▓▓    │                           1 ─── T ─── 4
       Jy   ▓▓▓▓▓▓▓   Jy                                 │
       │    ▓▓▓▓▓▓▓    │                                 2
      (1)             (2)
     σ_SW ────Jx──── σ_SE
```
Neighbouring black plaquettes share a corner spin: the NE corner (leg 4) of a tensor is the SW corner (leg 1)
of the black plaquette up-right of it, and the NW corner (leg 3) is the SE corner (leg 2) of the one up-left of it.
The tensors therefore form a square lattice rotated by 45°, with the up-right plaquette as the E neighbour and the
up-left plaquette as the N neighbour. Every bond lies in exactly one black plaquette and every
spin is shared by two tensors, so a tensor holds two spins and four bonds. The weight is

```math
\\exp\\Big(β J_x (σ_{SW}σ_{SE} + σ_{NW}σ_{NE}) + β J_y (σ_{SE}σ_{NE} + σ_{SW}σ_{NW}) + \\frac{βh}{2} (σ_{SW} + σ_{SE} + σ_{NW} + σ_{NE})\\Big)
```

times `f(σ_SW, σ_SE, σ_NW, σ_NE)`, which is used for the impurities.
Negative `Jx`, `Jy` give the antiferromagnet; the tensor stays real.
Compatible with no symmetry. Defaults to `β = ising_βc` if the inverse temperature is not provided.

With `Jx = Jy` and `f` symmetric, the tensor is invariant under rotations.
This is the same layout as [`classical_potts`](@ref) with `Trivial` symmetry.

# A few advantages over [`classical_ising`](@ref)
[`classical_ising`](@ref) splits every bond weight with ``\\sqrt{\\cosh(βJ)}`` and ``\\sqrt{\\sinh(βJ)}``, so its legs are not the spins.
Here every entry is a Boltzmann weight, which gives:
- Any sign of the couplings: `J < 0` (antiferromagnet) gives a real, non-negative tensor, while ``\\sqrt{\\sinh(βJ)}`` is imaginary for ``J < 0`` in the [`classical_ising`](@ref) case.
- Simple impurities: because the legs are the spins, every observable is a function `f` of the leg values,
  e.g. the magnetisation, the staggered magnetisation or the energy, and is put symmetrically on all four corners or bonds.
- Staggered observables without a unit cell: every tensor has the same two sublattice spins at the same corners,
  so the staggered magnetisation is a uniform impurity.

# Examples
```julia
    classical_ising_plaquette()                         # isotropic ferromagnet at βc
    classical_ising_plaquette(0.5; h = 0.1)             # with magnetic field
    classical_ising_plaquette(0.5; Jx = -1.0, Jy = -1.0) # antiferromagnet
```

!!! info
    A tensor holds two spins. When calculating the free energy with [`free_energy`](@ref),
    set the `initial_size` keyword argument to `2.0` to get the free energy per spin.

See also: [`classical_ising_plaquette_impurity`](@ref), [`classical_ising_plaquette_energy_impurity`](@ref), [`classical_ising`](@ref).
"""
classical_ising_plaquette(β::Real; kwargs...) = classical_ising_plaquette(Trivial, β; kwargs...)
classical_ising_plaquette(; kwargs...) = classical_ising_plaquette(ising_βc; kwargs...)
classical_ising_plaquette(::Type{Trivial}; kwargs...) = classical_ising_plaquette(Trivial, ising_βc; kwargs...)
function classical_ising_plaquette(::Type{Trivial}, β::Real; T::Type{<:Number} = Float64, h = 0.0, Jx = 1.0, Jy = 1.0, f = (σSW, σSE, σNW, σNE) -> 1)
    spin = (1, -1)
    t = zeros(T, 2, 2, 2, 2)
    for (w, s, n, e) in Iterators.product(1:2, 1:2, 1:2, 1:2)
        σSW, σSE, σNW, σNE = spin[w], spin[s], spin[n], spin[e]
        # horizontal bonds: bottom and top, vertical bonds: right and left
        bonds = Jx * (σSW * σSE + σNW * σNE) + Jy * (σSE * σNE + σSW * σNW)
        # every spin belongs to two tensors, so each tensor gets half of its field term
        field = h * (σSW + σSE + σNW + σNE) / 2
        t[w, s, n, e] = exp(β * (bonds + field)) * f(σSW, σSE, σNW, σNE)
    end
    return TensorMap(t, ℂ^2 ⊗ ℂ^2 ← ℂ^2 ⊗ ℂ^2)
end

"""
    classical_ising_plaquette_impurity(; kwargs...)
    classical_ising_plaquette_impurity(β::Real; kwargs...)
    classical_ising_plaquette_impurity(::Type{Trivial}; kwargs...)
    classical_ising_plaquette_impurity(::Type{Trivial}, β::Real; T::Type{<:Number} = Float64, h = 0.0, Jx = 1.0, Jy = 1.0, order::Integer = 1, staggered::Bool = false)

Constructs the plaquette tensor [`classical_ising_plaquette`](@ref) with the magnetisation impurity ``m^{order}``, where

```math
m = \\frac{σ_{SW} + σ_{SE} + σ_{NW} + σ_{NE}}{4}, \\qquad m_s = \\frac{σ_{SW} + σ_{NE} - σ_{SE} - σ_{NW}}{4} \\quad (\\texttt{staggered = true}).
```

Every spin is in two tensors, so ``\\frac{1}{N_t} \\sum m = \\frac{1}{N} \\sum σ`` with ``N = 2 N_t`` spins:
[`ImpurityHOTRG`](@ref) gives the moments of the magnetisation per spin.
SW and NE are on one sublattice and SE and NW on the other, in every tensor, so the staggered magnetisation
is a uniform impurity here: no 2×2 blocks are needed.
The order `0` gives the pure tensor [`classical_ising_plaquette`](@ref).

# Examples
```julia
    β = 0.5 
    T = classical_ising_plaquette(β; Jx = -1.0, Jy = -1.0) # antiferromagnet: negative couplings
    T_imps = [classical_ising_plaquette_impurity(β; Jx = -1.0, Jy = -1.0, order = k, staggered = true) for k in 1:4]
    data = run!(ImpurityHOTRG(T, T_imps), truncrank(16), maxiter(10))
    sqrt(impurity_moment(data, 2)) # staggered magnetisation
    binder_ratio(data)
```

See also: [`classical_ising_plaquette`](@ref), [`classical_ising_plaquette_energy_impurity`](@ref), [`classical_ising_impurity`](@ref).
"""
classical_ising_plaquette_impurity(β::Real; kwargs...) = classical_ising_plaquette_impurity(Trivial, β; kwargs...)
classical_ising_plaquette_impurity(; kwargs...) = classical_ising_plaquette_impurity(ising_βc; kwargs...)
classical_ising_plaquette_impurity(::Type{Trivial}; kwargs...) = classical_ising_plaquette_impurity(Trivial, ising_βc; kwargs...)
function classical_ising_plaquette_impurity(::Type{Trivial}, β::Real; T::Type{<:Number} = Float64, h = 0.0, Jx = 1.0, Jy = 1.0, order::Integer = 1, staggered::Bool = false)
    order ≥ 0 || throw(ArgumentError("The order of the impurity must be non-negative"))
    if staggered
        # SW and NE on sublattice A, SE and NW on sublattice B
        m = (σSW, σSE, σNW, σNE) -> ((σSW + σNE - σSE - σNW) / 4)^order
    else
        m = (σSW, σSE, σNW, σNE) -> ((σSW + σSE + σNW + σNE) / 4)^order
    end
    return classical_ising_plaquette(Trivial, β; T, h, Jx, Jy, f = m)
end

"""
    classical_ising_plaquette_energy_impurity(; kwargs...)
    classical_ising_plaquette_energy_impurity(β::Real; kwargs...)
    classical_ising_plaquette_energy_impurity(::Type{Trivial}; kwargs...)
    classical_ising_plaquette_energy_impurity(::Type{Trivial}, β::Real; T::Type{<:Number} = Float64, h = 0.0, Jx = 1.0, Jy = 1.0, order::Integer = 1)

Constructs the plaquette tensor [`classical_ising_plaquette`](@ref) with the energy impurity ``e^{order}``, where

```math
e = -\\frac{1}{2} \\Big(J_x (σ_{SW}σ_{SE} + σ_{NW}σ_{NE}) + J_y (σ_{SE}σ_{NE} + σ_{SW}σ_{NW})\\Big)
```

is the energy of the four bonds of the plaquette divided by its two spins. Every bond is in exactly one
tensor, so [`ImpurityHOTRG`](@ref) gives the moments of the energy per spin (without the field term).
The insertion is symmetric over the four bonds. The order `0` gives the pure tensor [`classical_ising_plaquette`](@ref).

# Examples
```julia
    β = 0.4
    T = classical_ising_plaquette(β)
    T_imps = [classical_ising_plaquette_energy_impurity(β; order = k) for k in 1:2]
    data = run!(ImpurityHOTRG(T, T_imps), truncrank(16), maxiter(10))
    u = impurity_moment(data, 1) # internal energy per spin
```

See also: [`classical_ising_plaquette`](@ref), [`classical_ising_plaquette_impurity`](@ref).
"""
classical_ising_plaquette_energy_impurity(β::Real; kwargs...) = classical_ising_plaquette_energy_impurity(Trivial, β; kwargs...)
classical_ising_plaquette_energy_impurity(; kwargs...) = classical_ising_plaquette_energy_impurity(ising_βc; kwargs...)
classical_ising_plaquette_energy_impurity(::Type{Trivial}; kwargs...) = classical_ising_plaquette_energy_impurity(Trivial, ising_βc; kwargs...)
function classical_ising_plaquette_energy_impurity(::Type{Trivial}, β::Real; T::Type{<:Number} = Float64, h = 0.0, Jx = 1.0, Jy = 1.0, order::Integer = 1)
    order ≥ 0 || throw(ArgumentError("The order of the impurity must be non-negative"))
    # energy of the four bonds, per spin (two spins per tensor)
    e = (σSW, σSE, σNW, σNE) -> (-(Jx * (σSW * σSE + σNW * σNE) + Jy * (σSE * σNE + σSW * σNW)) / 2)^order
    return classical_ising_plaquette(Trivial, β; T, h, Jx, Jy, f = e)
end

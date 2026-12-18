"""
    sixteenvertex(; kwargs...)
    sixteenvertex(::Type{Trivial}; T::Type{<:Number} = Float64, a = 1.0, b = 1.0, c = 1.0, d = 1.0, e = 1.0, f = 1.0, g = 1.0, h = 1.0)
    sixteenvertex(::Type{Z2Irrep}; T::Type{<:Number} = Float64, a = 1.0, b = 1.0, c = 1.0, d = 1.0, e = 1.0, f = 1.0, g = 1.0, h = 1.0)

Constructs the partition function tensor for the sixteen-vertex model with a given symmetry type and coupling constants `a`, `b`, `c`, `d`, `e`, `f`, `g` and `h`.
Compatible with no symmetry or Z2 symmetry (reversal of all arrows) on each of its spaces.

# Vertices
Each leg carries an arrow: value 1 (`+`) points right/up, value 2 (`-`) points left/down.
The signs below each vertex are the arrows on legs `(1, 2, 3, 4)` of `T[1 2; 3 4]`.
```
   legs                  a                           b

     3             ↑           ↓               ↑           ↓
     |             |           |               |           |
 1 --┼-- 4      →--┼--→     ←--┼--←         ←--┼--←     →--┼--→
     |             |           |               |           |
     2             ↑           ↓               ↑           ↓

                (++++)      (----)          (-++-)      (+--+)

                         c                           d
                                              (sink)     (source)
                   ↑           ↓               ↓           ↑
                   |           |               |           |
                →--┼--←     ←--┼--→         →--┼--←     ←--┼--→
                   |           |               |           |
                   ↓           ↑               ↑           ↓

                (+-+-)      (-+-+)          (++--)      (--++)

                         e                           f
                (3 in)      (3 out)         (3 in)      (3 out)
                   ↓           ↑               ↓           ↑
                   |           |               |           |
                →--┼--←     ←--┼--→         ←--┼--←     →--┼--→
                   |           |               |           |
                   ↓           ↑               ↑           ↓

                (+---)      (-+++)          (-+--)      (+-++)

                         g                           h
                (3 in)      (3 out)         (3 in)      (3 out)
                   ↓           ↑               ↑           ↓
                   |           |               |           |
                →--┼--→     ←--┼--←         →--┼--←     ←--┼--→
                   |           |               |           |
                   ↑           ↓               ↑           ↓

                (++-+)      (--+-)          (+++-)      (---+)
```
The two vertices that share a letter are related by reversing all arrows.

- `a`, `b`: both horizontal and vertical lines pass straight through, with equal (`a`) or opposite (`b`) signs.
- `c`: two arrows in, two out, with both horizontal and vertical lines reversing direction.
- `d`: all four arrows in (sink) or all four out (source).
- `e`, `f`, `g`, `h`: three arrows in and one out, or one in and three out. One leg has the opposite sign to the other three:
  leg 1 for `e`, leg 2 for `f`, leg 3 for `g` and leg 4 for `h`.

Setting `e = f = g = h = 0` gives the eight-vertex model, and additionally `d = 0` gives the six-vertex model.

The `Trivial` tensor is written in the arrow basis shown above. The `Z2Irrep` tensor is the same tensor in the rotated basis
`(|+⟩ ± |-⟩)/√2` on each leg, so its individual entries are combinations of the weights.

# Defaults
    - T: Float64
    - symmetry: Z2Irrep
    - a: 1.0
    - b: 1.0
    - c: 1.0
    - d: 1.0
    - e: 1.0
    - f: 1.0
    - g: 1.0
    - h: 1.0

# Examples
```julia
    sixteenvertex() # Default symmetry is `Z2Irrep`, all coupling constants are `1.0`.
    sixteenvertex(Trivial) # No symmetry with default coupling constants.
    sixteenvertex(Z2Irrep; T = ComplexF64, a = 2.0, b = 3.0, e = 0.5, h = 0.5) # Z2 symmetry with custom coupling constants and element type.
```

Note: The free energy density does not depend on the boundary conditions if all weights are strictly positive.
It can when some weights vanish, e.g. in the six-vertex limit `d = e = f = g = h = 0` (see [`sixvertex`](@ref)).
"""
function sixteenvertex(; kwargs...)
    return sixteenvertex(Z2Irrep; kwargs...)
end
function sixteenvertex(::Type{Trivial}; T::Type{<:Number} = Float64, a = 1.0, b = 1.0, c = 1.0, d = 1.0, e = 1.0, f = 1.0, g = 1.0, h = 1.0)
    d = T[
        a g h d
        e c b f
        f b c e
        d h g a
    ]
    return TensorMap(d, ℂ^2 ⊗ ℂ^2, ℂ^2 ⊗ ℂ^2)
end

function sixteenvertex(
        ::Type{Z2Irrep}; T::Type{<:Number} = Float64,
        a = 1.0, b = 1.0, c = 1.0, d = 1.0,
        e = 1.0, f = 1.0, g = 1.0, h = 1.0
    )
    # leg basis: |±⟩ = (|↑⟩ ± |↓⟩)/√2, Z2 charge 0 ↔ |+⟩, 1 ↔ |−⟩
    pspace = Z2Space(0 => 1, 1 => 1)
    t = zeros(T, pspace ⊗ pspace ← pspace ⊗ pspace)

    S1, S2, S3, S4 = a + d, b + c, e + f, g + h    # reversal-even combinations
    D1, D2, D3, D4 = a - d, b - c, e - f, g - h    # reversal-odd combinations

    block(t, Z2Irrep(0)) .= T[
        S1 + S2 + S3 + S4  S1 - S2 + S3 - S4
        S1 - S2 - S3 + S4  S1 + S2 - S3 - S4
    ] ./ 2
    block(t, Z2Irrep(1)) .= T[
        D1 - D2 - D3 - D4  D1 + D2 - D3 + D4
        D1 + D2 + D3 - D4  D1 - D2 + D3 + D4
    ] ./ 2
    return t
end

"""
    vertex_polarization_impurity(; kwargs...)
    vertex_polarization_impurity(::Type{Trivial}; T::Type{<:Number} = Float64, order::NTuple{2, Integer} = (1, 0), staggered::Bool = false, a = 1.0, b = 1.0, c = 1.0, d = 1.0, e = 1.0, f = 1.0, g = 1.0, h = 1.0)

Constructs the vertex tensor [`sixteenvertex`](@ref) with the polarisation impurity ``p_x^{n_x} p_y^{n_y}``,
`order = (n_x, n_y)`, where

```math
p_x = \\frac{σ_W + σ_E}{2}, \\qquad p_y = \\frac{σ_S + σ_N}{2}
```

and ``σ = +1`` for an arrow pointing right/up (`+`) and ``σ = -1`` for an arrow pointing left/down (`-`),
with `W`, `S`, `N` and `E` the legs `(1, 2, 3, 4)` of `T[1 2; 3 4]`. A horizontal edge is the E leg of one site and the
W leg of the next, so ``\\sum_{\\text{sites}} p_x = \\sum_{\\text{horizontal edges}} σ``.
[`ImpurityHOTRG`](@ref) then gives the moments of the polarisation per site, the ferroelectric order parameter.
The order `(0, 0)` gives the pure tensor. Compatible with no symmetry, as the impurity breaks the ℤ₂ symmetry.

The weights default to `1.0`, as in [`sixteenvertex`](@ref): set `e = f = g = h = 0` for the eight-vertex model,
and additionally `d = 0` for the six-vertex model.

# Staggered polarisation
`staggered = true` gives the antiferroelectric order parameter, the staggered polarisation
```math
p^s_x = (-1)^{x+y} \\frac{σ_E - σ_W}{2}, \\qquad p^s_y = (-1)^{x+y} \\frac{σ_N - σ_S}{2},
```
such that ``\\sum_{\\text{sites}} p^s_x = \\sum_{\\text{horizontal edges}} (-1)^{x+y} σ``, with ``(x, y)`` the site to the left of the edge.

It is computed as the uniform polarisation of the same model with the weights swapped as
``a ↔ d``, ``b ↔ c``, ``e ↔ f`` and ``g ↔ h``. Reversing the W and S arrows on the even sites (``x + y`` even)
and the N and E arrows on the odd sites turns ``p^s`` into ``p`` on every site and permutes the vertices as above,
in the same way on both sublattices. Every edge joins an even and an odd site, which agree on whether it is reversed,
so this maps the configurations one-to-one and the partition function is unchanged.

!!! warning "Use the pure tensor with swapped weights"
    With `staggered = true` the impurity tensors are tensors of the relabelled model, i.e. the model with swapped weights.
    [`ImpurityHOTRG`](@ref) computes the moments as ``\\mathrm{Tr}\\, S / \\mathrm{Tr}\\, T``, with the impurity tensor ``S``
    surrounded by copies of the pure tensor `T`, so `T` must be a tensor of that same relabelled model:
    `T = vertex_polarization_impurity(Trivial; order = (0, 0), staggered = true, weights...)`,
    which equals `sixteenvertex(Trivial; a = d, b = c, c = b, d = a, e = f, f = e, g = h, h = g)`.
    With `T = sixteenvertex(Trivial; weights...)` one relabelled site sits among sites that are not relabelled: the edges
    around the impurity are reversed on one side only, which is not a configuration of either model, and the result is meaningless.

# Examples
```julia
    # six-vertex model in the ferroelectric phase, Δ = (a² + b² - c²) / 2ab > 1
    weights = (a = 1.0, b = 0.3, c = 0.3, d = 0.0, e = 0.0, f = 0.0, g = 0.0, h = 0.0)
    T = sixteenvertex(Trivial; weights...)
    T_imps = Dict((nx, ny) => vertex_polarization_impurity(Trivial; order = (nx, ny), weights...) for nx in 0:2, ny in 0:1 if (nx, ny) != (0, 0))
    data = run!(ImpurityHOTRG(T, T_imps), truncrank(16), maxiter(10))
    impurity_moment(data, (2, 0)) # ≈ 1

    # six-vertex model in the antiferroelectric phase, Δ < -1: the staggered polarisation
    weights = (a = 1.0, b = 1.0, c = 3.0, d = 0.0, e = 0.0, f = 0.0, g = 0.0, h = 0.0)
    T = vertex_polarization_impurity(Trivial; order = (0, 0), staggered = true, weights...) # pure tensor with swapped weights
    T_imps = [vertex_polarization_impurity(Trivial; order = (k, 0), staggered = true, weights...) for k in 1:4]
    data = run!(ImpurityHOTRG(T, T_imps), truncrank(16), maxiter(10))
    binder_ratio(data)
```

See also: [`sixteenvertex`](@ref), [`vertex_energy_impurity`](@ref), [`impurity_moment`](@ref).
"""
vertex_polarization_impurity(; kwargs...) = vertex_polarization_impurity(Trivial; kwargs...)
function vertex_polarization_impurity(
        ::Type{Trivial}; T::Type{<:Number} = Float64, order::NTuple{2, Integer} = (1, 0), staggered::Bool = false,
        a = 1.0, b = 1.0, c = 1.0, d = 1.0, e = 1.0, f = 1.0, g = 1.0, h = 1.0
    )
    all(≥(0), order) || throw(ArgumentError("The order of the impurity must be non-negative, got $order"))
    nx, ny = order
    if staggered
        # the staggered polarisation is the uniform polarisation of the model with swapped weights
        a, b, c, d, e, f, g, h = d, c, b, a, f, e, h, g
    end
    # the observable is diagonal in the arrows: multiply every weight by its value
    t = convert(Array, sixteenvertex(Trivial; T, a, b, c, d, e, f, g, h))
    arrow = (1, -1)
    for (i1, i2, i3, i4) in Iterators.product(1:2, 1:2, 1:2, 1:2)
        # arrows ±1 on the four legs
        σw, σs, σn, σe = arrow[i1], arrow[i2], arrow[i3], arrow[i4]
        # half of every edge: the other half is counted by the neighbour
        t[i1, i2, i3, i4] *= ((σw + σe) / 2)^nx * ((σs + σn) / 2)^ny
    end
    return TensorMap(t, ℂ^2 ⊗ ℂ^2 ← ℂ^2 ⊗ ℂ^2)
end

"""
    vertex_energy_impurity(; kwargs...)
    vertex_energy_impurity(::Type{Trivial}; T::Type{<:Number} = Float64, order::Integer = 1, a = 1.0, b = 1.0, c = 1.0, d = 1.0, e = 1.0, f = 1.0, g = 1.0, h = 1.0)

Constructs the vertex tensor [`sixteenvertex`](@ref) with the energy impurity ``ε^{order}``, where
``ε = -\\ln w`` is the energy of the vertex, i.e. the weights are read as ``w = e^{-ε}``.
Vertices with ``w = 0`` never occur and get 0. The weights must be non-negative.
The order `0` gives the pure tensor. Compatible with no symmetry.

For weights ``w = e^{-βε_0}`` the internal energy per site is ``u = ⟨\\bar ε⟩ / β``.
The weights default to `1.0`, as in [`sixteenvertex`](@ref): set `e = f = g = h = 0` for the eight-vertex model,
and additionally `d = 0` for the six-vertex model.

# Examples
```julia
    β = 0.5 # F-model: ε_a = ε_b = 1, ε_c = 0
    weights = (a = exp(-β), b = exp(-β), c = 1.0, d = 0.0, e = 0.0, f = 0.0, g = 0.0, h = 0.0)
    T = sixteenvertex(Trivial; weights...)
    T_imps = [vertex_energy_impurity(Trivial; order = k, weights...) for k in 1:2]
    data = run!(ImpurityHOTRG(T, T_imps), truncrank(16), maxiter(10))
    u = impurity_moment(data, 1) / β
```

See also: [`sixteenvertex`](@ref), [`vertex_polarization_impurity`](@ref), [`impurity_moment`](@ref).
"""
vertex_energy_impurity(; kwargs...) = vertex_energy_impurity(Trivial; kwargs...)
function vertex_energy_impurity(::Type{Trivial}; T::Type{<:Number} = Float64, order::Integer = 1, weights...)
    order ≥ 0 || throw(ArgumentError("The order of the impurity must be non-negative"))
    t = convert(Array, sixteenvertex(Trivial; T, weights...))
    # ε = -ln w only makes sense for real w ≥ 0
    all(w -> isreal(w) && real(w) ≥ 0, t) || throw(ArgumentError("The energy impurity needs real, non-negative weights"))
    for I in eachindex(t)
        w = t[I]
        # w = 0: forbidden vertex, it stays 0 (avoids 0 * log(0) = NaN)
        t[I] = iszero(w) ? zero(w) : w * (-log(w))^order
    end
    return TensorMap(t, ℂ^2 ⊗ ℂ^2 ← ℂ^2 ⊗ ℂ^2)
end

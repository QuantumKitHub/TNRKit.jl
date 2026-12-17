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

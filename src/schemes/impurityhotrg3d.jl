"""
$(TYPEDEF)

3D Impurity method for Higher-Order Tensor Renormalization Group on the cubic lattice, for moments of
**arbitrary order** of (at most two) on-site operators, typically an order parameter (e.g. the magnetisation).

This is the 3D version of [`ImpurityHOTRG`](@ref): the pure tensor `T` is coarse-grained as in [`HOTRG_3D`](@ref),
together with a set of impurity tensors ``S_{a,b}``, where the initial impurity tensor of order `(a, b)` is the single
site tensor with the operator ``A^a B^b`` inserted on that site.
At each of the three HOTRG sub-steps (along z, x and y) the impurity tensors are updated with the binomial rule
```math
S_{a,b} \\leftarrow \\frac{1}{2^{a+b}} \\sum_{i=0}^{a} \\sum_{j=0}^{b} \\binom{a}{i}\\binom{b}{j} \\; R\\left(S_{i,j}, S_{a-i,b-j}\\right)
```
where ``S_{0,0} = T`` is the pure tensor and ``R(X, Y)`` is the 3D HOTRG contraction of the tensors `X` and `Y`
with the isometries of the **pure** tensor. The moments are then obtained as ``⟨A^a B^b⟩ = \\mathrm{Tr}\\, S_{a,b} / \\mathrm{Tr}\\, T``,
which can be extracted from the output of `run!` with [`impurity_moment`](@ref),
[`binder_ratio`](@ref) and [`binder_cumulant`](@ref).
See [`ImpurityHOTRG`](@ref) for the meaning of the two operators ``A`` and ``B``.

!!! info "Which orders need to be provided?"
    To update ``S_{a,b}`` all ``S_{i,j}`` with ``i ≤ a`` and ``j ≤ b`` are needed.
    Therefore the provided set of orders must be *closed downwards*: if `(a, b)` is given,
    `(a - 1, b)` (if `a > 0`) and `(a, b - 1)` (if `b > 0`) must be given as well.
    The cost per step scales as ``\\sum_{(a,b)} (a+1)(b+1)`` 3D HOTRG contractions.

# Constructors
    $(FUNCTIONNAME)(T, T_imp_order1)                                         # first order only
    $(FUNCTIONNAME)(T, [T_imp_order1, T_imp_order2, ..., T_imp_orderN])      # one impurity A, up to order N
    $(FUNCTIONNAME)(T, Dict((a, b) => T_imp_ab, ...))                        # general (two impurities A and B)
    $(FUNCTIONNAME)(T, T_imp_order1_1, T_imp_order1_2, T_imp_order2)         # legacy 2nd order constructor

The legacy constructor is equivalent to `ImpurityHOTRG_3D(T, Dict((1, 0) => T_imp_order1_1, (0, 1) => T_imp_order1_2, (1, 1) => T_imp_order2))`,
i.e. `T_imp_order1_1` holds ``A``, `T_imp_order1_2` holds ``B`` and `T_imp_order2` holds ``AB``.
All impurity tensors must have the same type and spaces as `T`, which must be a 3D tensor (2 codomain and 4 domain legs).

# Running the algorithm
    run!(::ImpurityHOTRG_3D, trunc::TruncationStrategy, stop::Stopcrit[, finalizer=ImpurityHOTRG_Finalizer(scalartype(T)), finalize_beginning=true, verbosity=1])

Each step rescales the lattice by a (linear) factor of 2.

The default finalizer returns, at every iteration, a `NamedTuple` `(norm = n, moments = Dict((a, b) => ⟨Āᵃ B̄ᵇ⟩))`.
Use `getindex.(data, 1)` (or `getproperty.(data, :norm)`) for [`free_energy`](@ref) with `scalefactor = 8.0`.

!!! info "verbosity levels"
    - 0: No output
    - 1: Print information at start and end of the algorithm
    - 2: Print information at each step

# Examples
```julia
# 3D Ising model: ⟨m⟩, ⟨m²⟩, ⟨m³⟩, ⟨m⁴⟩ and the Binder ratio
β = 0.22
T = classical_ising_3D(Trivial, β)
T_imps = [classical_ising_3D_impurity(β; order = k) for k in 1:4]
scheme = ImpurityHOTRG_3D(T, T_imps)
data = run!(scheme, truncrank(6), maxiter(20))

m2 = impurity_moment(data, 2)
U4 = binder_ratio(data)
f = free_energy(getindex.(data, 1), β; scalefactor = 8.0)
```

# Fields

$(TYPEDFIELDS)

# References
Based on the 2D [`ImpurityHOTRG`](@ref) scheme, which is based on:
* [Morita et al 10.1016/j.cpc.2018.10.014 (2018)](@cite morita2019)
* [Xie et. al. Phys. Rev. B 86 (2012)](@cite xie2012)
"""
mutable struct ImpurityHOTRG_3D{E, S, TT <: AbstractTensorMap{E, S, 2, 4}} <: TNRScheme{E, S}
    "Central Tensor"
    T::TT

    "Impurity tensors, `T_imp[(a, b)]` is the impurity tensor of order (a, b), i.e. with A^a B^b inserted"
    T_imp::Dict{NTuple{2, Int}, TT}

    function ImpurityHOTRG_3D(T::TT, T_imp::Dict{NTuple{2, Int}, TT}) where {E, S, TT <: AbstractTensorMap{E, S, 2, 4}}
        isempty(T_imp) && throw(ArgumentError("At least one impurity tensor must be given"))
        for ((a, b), T_ab) in T_imp
            (a ≥ 0 && b ≥ 0) || throw(ArgumentError("Orders must be non-negative, got ($a, $b)"))
            (a, b) != (0, 0) || throw(ArgumentError("Order (0, 0) is reserved for the pure tensor T"))
            space(T_ab) == space(T) || throw(ArgumentError("The impurity tensor of order ($a, $b) must have the same spaces as T"))
            # The update of S_{a,b} needs all S_{i,j} with i ≤ a and j ≤ b (closed downwards)
            for lower in ((a - 1, b), (a, b - 1))
                (any(<(0), lower) || lower == (0, 0) || haskey(T_imp, lower)) ||
                    throw(ArgumentError("Order ($a, $b) requires order $lower to be given as well"))
            end
        end
        return new{E, S, TT}(T, copy(T_imp))
    end
end

# General constructor: any dictionary with (a, b) => T_ab
function ImpurityHOTRG_3D(T::TT, T_imp::AbstractDict) where {TT <: AbstractTensorMap{<:Any, <:Any, 2, 4}}
    return ImpurityHOTRG_3D(T, Dict{NTuple{2, Int}, TT}(T_imp))
end

# One impurity A: T_imp[k] is the impurity tensor of order k (i.e. order (k, 0))
function ImpurityHOTRG_3D(T::TT, T_imp::AbstractVector{TT}) where {TT <: AbstractTensorMap}
    return ImpurityHOTRG_3D(T, Dict((k, 0) => T_k for (k, T_k) in enumerate(T_imp)))
end

# First order only
function ImpurityHOTRG_3D(T::TT, T_imp_order1::TT) where {TT <: AbstractTensorMap}
    return ImpurityHOTRG_3D(T, [T_imp_order1])
end

# Legacy second order constructor (two first order impurities A and B, often ϕ and ϕ†, and their product AB)
function ImpurityHOTRG_3D(T::TT, T_imp_order1_1::TT, T_imp_order1_2::TT, T_imp_order2::TT) where {TT <: AbstractTensorMap}
    return ImpurityHOTRG_3D(T, Dict((1, 0) => T_imp_order1_1, (0, 1) => T_imp_order1_2, (1, 1) => T_imp_order2))
end

# Binomial update of all impurity tensors for one 3D HOTRG step (along z).
# `step_fun` is `_step_hotrg3d` and `Ux`, `Uy` the isometries (of the pure tensor).
# For example for order (2, 0): S_2 <- 1/4 * (R(T, S_2) + 2 R(S_1, S_1) + R(S_2, T)),
# and for order (1, 1):         S_11 <- 1/4 * (R(T, S_11) + R(S_01, S_10) + R(S_10, S_01) + R(S_11, T)).
function _step_impurities(
        step_fun::F, T::TT, T_imp::Dict{NTuple{2, Int}, TT}, Ux::AbstractTensorMap, Uy::AbstractTensorMap
    ) where {F <: Function, TT <: AbstractTensorMap}
    # Tensor of order (i, j), where (0, 0) is the pure tensor
    tensor_of_order(order) = order == (0, 0) ? T : T_imp[order]

    T_imp_new = empty(T_imp)
    for (a, b) in keys(T_imp)
        T_imp_new[(a, b)] = (1 / 2^(a + b)) * sum(
            binomial(a, i) * binomial(b, j) *
                step_fun(tensor_of_order((i, j)), tensor_of_order((a - i, b - j)), Ux, Uy)
                for i in 0:a for j in 0:b
        )
    end
    return T_imp_new
end

function _step_z_dir!(scheme::ImpurityHOTRG_3D, trunc::TruncationStrategy)
    Ux, = _get_hotrg3d_xproj(scheme.T, scheme.T, trunc)
    Uy, = _get_hotrg3d_yproj(scheme.T, scheme.T, trunc)

    # The impurities must be combined with the pure tensor from before this step
    T = _step_hotrg3d(scheme.T, scheme.T, Ux, Uy)
    T_imp = _step_impurities(_step_hotrg3d, scheme.T, scheme.T_imp, Ux, Uy)

    scheme.T = T
    scheme.T_imp = T_imp
    return scheme
end

function _rotate_tensors!(scheme::ImpurityHOTRG_3D)
    scheme.T = permute(scheme.T, ((6, 4), (2, 3, 1, 5)))
    for (a, b) in keys(scheme.T_imp)
        scheme.T_imp[(a, b)] = permute(scheme.T_imp[(a, b)], ((6, 4), (2, 3, 1, 5)))
    end
    return scheme
end

function step!(scheme::ImpurityHOTRG_3D, trunc::TruncationStrategy)
    # z-direction
    _step_z_dir!(scheme, trunc)
    _rotate_tensors!(scheme)

    # x-direction
    _step_z_dir!(scheme, trunc)
    _rotate_tensors!(scheme)

    # y-direction
    _step_z_dir!(scheme, trunc)
    _rotate_tensors!(scheme)

    return scheme
end

function Base.show(io::IO, scheme::ImpurityHOTRG_3D)
    println(io, "ImpurityHOTRG_3D - Impurity Higher Order TRG")
    println(io, "  * T: $(summary(scheme.T))")
    for order in sort!(collect(keys(scheme.T_imp)))
        println(io, "  * T_imp[$order]: $(summary(scheme.T_imp[order]))")
    end
    return nothing
end

function run!(scheme::ImpurityHOTRG_3D{E}, trscheme::TruncationStrategy, criterion::stopcrit; kwargs...) where {E}
    return run!(scheme, trscheme, criterion, ImpurityHOTRG_Finalizer(E); kwargs...)
end

module FlatPOVMs

using LinearAlgebra

export
    FlatPOVM,
    normalize!,
    normalize,
    binary_pauli_povms

include("types.jl")
include("utils.jl")
include("pauli_basis.jl")
include("binary_pauli.jl")

end

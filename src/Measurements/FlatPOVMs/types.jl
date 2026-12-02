"""
    FlatPOVM

Common container for all measurement families.
"""
mutable struct FlatPOVM
    povms::Vector{Matrix{ComplexF64}}
    outcome_dim::Int
    num_povms::Int
    normalized::Bool
    name::String
end

function normalize!(povm::FlatPOVM)
    if povm.normalized
        return povm
    end

    povm.povms ./= povm.num_povms
    povm.normalized = true

    return povm
end

function normalize(povm::FlatPOVM)
    povm_tmp = FlatPOVM(povm.povms, povm.outcome_dim, povm.num_povms, povm.normalized, povm.name)

    normalize!(povm_tmp)

    return povm_tmp
end

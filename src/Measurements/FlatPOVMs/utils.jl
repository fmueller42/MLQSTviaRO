@inline function Id(d::Int)
    d >= 1 || throw(ArgumentError("dimension must be positive."))
    return Matrix{ComplexF64}(I, d, d)
end

@inline function maybe_normalize!(
    effects::Vector{Matrix{ComplexF64}},
    num_povms::Int,
    normalize::Bool,
)
    if normalize
        scale = 1.0 / num_povms
        @inbounds for A in effects
            A .*= scale
        end
    end
    return effects
end

function kron_all(ops::AbstractVector{<:AbstractMatrix})
    isempty(ops) && throw(ArgumentError("Need at least one operator."))

    out = Matrix{ComplexF64}(ops[1])
    @inbounds for k in 2:length(ops)
        out = kron(out, ops[k])
    end
    return out
end

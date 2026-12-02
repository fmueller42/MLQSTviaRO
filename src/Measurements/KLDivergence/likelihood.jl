function kl_divergence_diff(
    p::Vector{Float64},
    q1::Vector{Float64},
    q2::Vector{Float64}
)
    val = 0.0

    @inbounds for j in eachindex(p, q1, q2)
        val += weighted_log_ratio(p[j], q2[j], q1[j])
    end

    return val
end

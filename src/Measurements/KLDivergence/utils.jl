const PROB_FLOOR = 1e-16

@inline safe_q(q::Float64) = clamp(q, PROB_FLOOR, 1.0)

@inline function weighted_log_ratio(p::Float64, q_num::Float64, q_den::Float64)
    if p <= 0.0
        return 0.0
    else
        return p * (log(safe_q(q_num)) - log(safe_q(q_den)))
    end
end

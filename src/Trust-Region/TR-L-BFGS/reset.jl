function reset!(
    mem::MemorySLBFGS
)
    mem.m = 0
end

function reset!(
    mem::MemorySLBFGS,
    γ0::Float64
)
    mem.m = 0
    mem.γ0 = γ0
end

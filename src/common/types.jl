mutable struct MethodStats
    relEntropy::Vector{Float64}
    infidelity::Vector{Float64}
    L1::Vector{Float64}
    L2::Vector{Float64}
    nIter::Vector{Int}
    runtime::Vector{Float64}
    trace::Vector{NamedTuple}
    real_infidelity::Vector{Float64}
end

function MethodStats(nRuns)
    ms = MethodStats(
        Vector{Float64}(undef, nRuns),
        Vector{Float64}(undef, nRuns),
        Vector{Float64}(undef, nRuns),
        Vector{Float64}(undef, nRuns),
        Vector{Int}(undef, nRuns),
        Vector{Float64}(undef, nRuns),
        Vector{NTuple}(undef, nRuns),
        Vector{Float64}(undef, nRuns),
    )
    return ms
end

mutable struct StatsQST
    seed::Int
    nQubit::Int
    exact_data::Bool
    purity::Vector{Float64}
    purity_initial::Vector{Float64}
    relEntropyBase::Vector{Float64}
    entropy::Vector{Float64}
    measurement::Vector{Int}
    physicalState::Vector{Bool}
    methods::Dict{String, MethodStats}
end

function StatsQST(nRuns, seed, nQubit, exact_data, methods)
    qstat = StatsQST(
        seed,
        nQubit,
        exact_data,
        Vector{Float64}(undef, nRuns),
        Vector{Float64}(undef, nRuns),
        Vector{Float64}(undef, nRuns),
        Vector{Float64}(undef, nRuns),
        Vector{Int}(undef, nRuns),
        Vector{Bool}(undef, nRuns),
        Dict{String, MethodStats}()
    )

    for name in methods
        qstat.methods[name] = MethodStats(nRuns)
    end

    return qstat
end

const TRACE_MAGIC = 0x51535454524143 % UInt64
const TRACE_VERSION = Int32(1)

struct IterationTrace
    path::String
    d::Int
    r::Int
    free::Channel{Matrix{ComplexF64}}
    full::Channel{Tuple{Int,Float64,Float64,Matrix{ComplexF64}}}
    writer::Task
    n::Base.RefValue{Int}
end

function IterationTrace(path::AbstractString, d::Integer, r::Integer; buffer::Integer = 8)
    io = open(path, "w")
    write(io, TRACE_MAGIC)
    write(io, TRACE_VERSION)
    write(io, Int64(d))
    write(io, Int64(r))

    free = Channel{Matrix{ComplexF64}}(buffer)
    for _ in 1:buffer
        put!(free, Matrix{ComplexF64}(undef, d, r))
    end
    full = Channel{Tuple{Int,Float64,Float64,Matrix{ComplexF64}}}(buffer)
    n = Ref(0)

    writer = Threads.@spawn begin
        try
            for (iteration, t, f, buf) in full
                write(io, Int64(iteration))
                write(io, Float64(t))
                write(io, Float64(f))
                write(io, buf)
                n[] += 1
                put!(free, buf)
            end
        finally
            close(io)
        end
    end
    bind(free, writer)
    bind(full, writer)

    return IterationTrace(String(path), Int(d), Int(r), free, full, writer, n)
end

function record!(trace::IterationTrace, iteration::Integer, t::Real, f::Real, u::AbstractMatrix{ComplexF64})
    buf = take!(trace.free)
    copyto!(buf, u)
    put!(trace.full, (Int(iteration), Float64(t), Float64(f), buf))
    return nothing
end

function trace_result(trace::IterationTrace)
    close(trace.full)
    wait(trace.writer)
    return (path = trace.path, d = trace.d, r = trace.r, n = trace.n[])
end

const TRACE_HEADER_BYTES = sizeof(UInt64) + sizeof(Int32) + 2 * sizeof(Int64)
trace_record_bytes(d::Integer, r::Integer) =
    sizeof(Int64) + 2 * sizeof(Float64) + d * r * sizeof(ComplexF64)

function _open_trace(path::AbstractString)
    filesize(path) >= TRACE_HEADER_BYTES ||
        error("not an IterationTrace file (too short for a header): $path")

    io = open(path, "r")
    magic = read(io, UInt64)
    version = read(io, Int32)
    d = Int(read(io, Int64))
    r = Int(read(io, Int64))

    if magic != TRACE_MAGIC || version != TRACE_VERSION
        close(io)
        magic == TRACE_MAGIC || error("not an IterationTrace file: $path")
        error("unsupported IterationTrace version $version in $path")
    end

    record_bytes = trace_record_bytes(d, r)
    n = div(filesize(path) - position(io), record_bytes)

    return io, d, r, n, record_bytes
end

"""
evaluate_trace(path, ρ_mle, ρ_true; stride = 1)
"""
function evaluate_trace(path::AbstractString, ρ_mle::AbstractMatrix,
        ρ_true::AbstractMatrix; stride::Integer = 1)
    stride >= 1 || throw(ArgumentError("stride must be positive, got $stride"))

    io, d, r, n, record_bytes = _open_trace(path)
    iterate_bytes = record_bytes - (sizeof(Int64) + 2 * sizeof(Float64))

    one_state = ρ_mle === ρ_true
    ρf = Matrix{ComplexF64}(ρ_mle)
    ρ0 = one_state ? ρf : Matrix{ComplexF64}(ρ_true)

    iterations = Int[]
    times = Float64[]
    fvals = Float64[]
    fid_mle = Float64[]
    fid_true = Float64[]

    u = Matrix{ComplexF64}(undef, d, r)

    try
        for i in 1:n
            iteration = Int(read(io, Int64))
            t = read(io, Float64)
            f = read(io, Float64)

            if !(i == 1 || i == n || (i - 1) % stride == 0)
                skip(io, iterate_bytes)
                continue
            end
            read!(io, u)

            nrm = norm(u)
            nrm > 0 || error("trace record $i in $path has a zero iterate")
            u ./= nrm

            F = fidelity_cholesky(ρf, u)

            push!(iterations, iteration)
            push!(times, t)
            push!(fvals, f)
            push!(fid_mle, F)
            push!(fid_true, one_state ? F : fidelity_cholesky(ρ0, u))
        end
    finally
        close(io)
    end

    return (path = String(path), d = d, r = r, n = n,
        iteration = iterations, t = times, f = fvals,
        fidelity = fid_mle, real_fidelity = fid_true)
end

function evaluate_trace(path::AbstractString, ρ_mle::AbstractMatrix,
        ρ_true::AbstractMatrix, p::QMTData, spec::QMTPOVM; stride::Integer = 1)
    stride >= 1 || throw(ArgumentError("stride must be positive, got $stride"))

    io, d, r, n, record_bytes = _open_trace(path)
    iterate_bytes = record_bytes - (sizeof(Int64) + 2 * sizeof(Float64))

    one_state = ρ_mle === ρ_true
    ρf = Matrix{ComplexF64}(ρ_mle)
    ρ0 = one_state ? ρf : Matrix{ComplexF64}(ρ_true)

    iterations = Int[]
    times = Float64[]
    fvals = Float64[]
    fgrads = Float64[]
    fid_mle = Float64[]
    fid_true = Float64[]

    u = Matrix{ComplexF64}(undef, d, r)
    σ = Matrix{ComplexF64}(undef, d, d)

    rg = similar(u)

    _, nq = PauliQMT._check_square_power2(ρ_true)
    work = _qmt_workspace(spec, ComplexF64, nq, p)

    try
        for i in 1:n
            iteration = Int(read(io, Int64))
            t = read(io, Float64)
            f = read(io, Float64)

            if !(i == 1 || i == n || (i - 1) % stride == 0)
                skip(io, iterate_bytes)
                continue
            end
            read!(io, u)

            nrm = norm(u)
            nrm > 0 || error("trace record $i in $path has a zero iterate")
            u ./= nrm

            mul!(σ, u, adjoint(u))
            _qmt_rgrad_c!(spec, rg, σ, p, u; work=work)
            nrg = norm(rg, Inf)

            F = fidelity_cholesky(ρf, u)

            push!(iterations, iteration)
            push!(times, t)
            push!(fvals, f)
            push!(fgrads, nrg)
            push!(fid_mle, F)
            push!(fid_true, one_state ? F : fidelity_cholesky(ρ0, u))
        end
    finally
        close(io)
    end

    return (path = String(path), d = d, r = r, n = n,
        iteration = iterations, t = times, f = fvals, fg = fgrads,
        fidelity = fid_mle, real_fidelity = fid_true)
end

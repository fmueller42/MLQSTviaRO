module KLDivergence

using LinearAlgebra
using Random

export
    kl_divergence_diff,
    project_tangent!

include("utils.jl")
include("likelihood.jl")
include("sphere.jl")

end

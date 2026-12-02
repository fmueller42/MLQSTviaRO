module Measurements

include("FlatPOVMs/FlatPOVMs.jl")
include("PauliQMT/PauliQMT.jl")
include("KLDivergence/KLDivergence.jl")
include("Probabilities/Probabilities.jl")

using .FlatPOVMs
using .PauliQMT
using .KLDivergence
using .Probabilities

end

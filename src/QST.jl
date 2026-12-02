module QST

using LinearAlgebra
using Random
using Distributions
using Optim
using NLSolversBase
using LineSearches
using JuMP
using SCS
import MathOptInterface as MOI

using BenchmarkTools

export StatsQST
export MethodStats
export FlatPOVM
export PauliQMT

export Measurements
export FlatPOVMs
export KLDivergence
export Probabilities

export QMTPOVM,
    WeightedQMTData,
    WeightedQMTWorkspace,
    WeightedQMTSphereCache,
    QMTData,
    qmt_weighted,
    qmt_num_entries,
    BinaryPauliPOVM,
    qmt_settings,
    qmt_setting_effects,
    pauli_string_index,
    qmt_num_settings,
    qmt_multinomial_noise,
    qmt_kl_divergence_and_probabilities!,
    qmt_update_sphere_cache_from_q!

export add_experiment!

export IterationTrace,
    record!,
    trace_result,
    evaluate_trace

export fidelity,
    infidelity

export probabilities!
export probabilities
export normalize_probabilities!
export multinomial_noise

export binary_pauli_povms
export normalize!

export kl_divergence_diff

export dirichlet_alpha_distribution
export random_dirichlet_state

export qmt_probabilities,
    qmt_probabilities!,
    qmt_kl_divergence,
    qmt_kl_divergence_tikhonov,
    qmt_kl_divergence_diff

export ProductPOVM,
    ProductQMTWorkspace,
    ProductQMTSphereCache,
    tetrahedral_qmt_povm,
    local_pauli_qmt_povm,
    local_pauli_setting_index,
    product_effects,
    flat_outcome_permutation,
    product_frequencies_from_flat

export qst_qmt_rlbfgs
export qst_qmt_lbfgs

export qst_qmt_tr_lbfgs
export qst_qmt_tr_sphere
export qst_qmt_tr_sphere_opt
export qst_qmt_tr_sphere_tikhonov
export qst_qmt_tr_cholesky
export qst_qmt_tr_cholesky_opt
export qst_qmt_tr_hybrid
export qst_qmt_tr_hybrid_sphere_opt
export qst_qmt_tr_hybrid_cholesky_opt
export qst_qmt_tr_lhybrid

export qst_sdp
export qst_qmt_sdp

export qst_linear_inversion
export qst_qmt_linear_inversion

export qst_qmt_pgd

include("common/types.jl")
include("common/helpers.jl")

include("common/utilities.jl")

include("Measurements/Measurements.jl")
using .Measurements: FlatPOVMs, PauliQMT, KLDivergence, Probabilities

using .Measurements.FlatPOVMs:
    FlatPOVM,
    normalize!,
    normalize,
    binary_pauli_povms

using .Measurements.PauliQMT:
    QMTConfig,
    _check_square_power2,
    qmt_probabilities,
    qmt_probabilities!,
    PauliQMTWorkspace,
    PauliQMTWorkspaceH,
    qmt_loglikelihood,
    qmt_kl_divergence,
    qmt_kl_divergence_tikhonov,
    qmt_kl_divergence_diff,
    qmt_kl_divergence_diff_from_x,
    qmt_egrad_loglikelihood,
    qmt_egrad_loglikelihood!,
    qmt_value_egrad_loglikelihood!,
    qmt_ehess_loglikelihood,
    qmt_ehess_loglikelihood!,
    qmt_ehess_loglikelihood_cached!,
    qmt_egrad_c_loglikelihood,
    qmt_egrad_c_loglikelihood!,
    qmt_rgrad_c_loglikelihood,
    qmt_rgrad_c_loglikelihood!,
    qmt_rgrad_c_loglikelihood_tikhonov!,
    PauliQMTSphereCache,
    qmt_update_sphere_cache!,
    qmt_update_sphere_cache_from_x!,
    qmt_kl_divergence_and_transform!,
    qmt_rhess_sphere_cached!,
    qmt_rgrad_sphere_cached!,
    TikhonovSphereCache,
    qmt_update_sphere_cache_tikhonov!,
    qmt_update_sphere_cache_tikhonov_from_transform!,
    qmt_kl_tikhonov_and_transform!,
    qmt_rhess_sphere_tikhonov!,
    qmt_rgrad_sphere_tikhonov!,
    QMTPOVM,
    BinaryPauliPOVM,
    qmt_settings,
    qmt_setting_effects,
    pauli_string_index,
    outcomes_per_setting,
    WeightedQMTData,
    qmt_weighted,
    qmt_num_entries,
    WeightedQMTWorkspace,
    WeightedQMTSphereCache,
    qmt_weighted_probabilities!,
    qmt_weighted_ehess_cached!,
    qmt_weighted_kl_diff,
    ProductPOVM,
    ProductQMTWorkspace,
    ProductQMTSphereCache,
    tetrahedral_qmt_povm,
    local_pauli_qmt_povm,
    local_pauli_setting_index,
    setting_index_digits,
    local_dim,
    num_outcomes,
    num_settings,
    product_effects,
    flat_outcome_permutation,
    product_frequencies_from_flat,
    qmt_kl_divergence_and_probabilities!,
    qmt_update_sphere_cache_from_q!

using .Measurements.KLDivergence:
    kl_divergence_diff,
    project_tangent!

using .Measurements.Probabilities:
    probabilities!,
    probabilities,
    normalize_probabilities!,
    multinomial_noise

include("common/qmt_measurement.jl")
include("common/trace.jl")

include("common/fidelity.jl")
include("common/quantum_states.jl")

include("L-BFGS/lbfgs_common.jl")
include("L-BFGS/qst_qmt_riemann.jl")
include("L-BFGS/qst_qmt_lagrange.jl")

include("Trust-Region/TR-L-BFGS/types.jl")
include("Trust-Region/TR-L-BFGS/geometry.jl")
include("Trust-Region/TR-L-BFGS/add_step.jl")
include("Trust-Region/TR-L-BFGS/apply.jl")
include("Trust-Region/TR-L-BFGS/reset.jl")
include("Trust-Region/TR-L-BFGS/subproblem.jl")
include("Trust-Region/TR-L-BFGS/update.jl")

include("Trust-Region/exact/tCG.jl")
include("Trust-Region/exact/tnCG.jl")
include("Trust-Region/qst_qmt_tr_lbfgs.jl")
include("Trust-Region/qst_qmt_tr_sphere.jl")
include("Trust-Region/qst_qmt_tr_sphere_tikhonov.jl")
include("Trust-Region/qst_qmt_tr_sphere_midx.jl")
include("Trust-Region/qst_qmt_tr_cholesky.jl")
include("Trust-Region/qst_qmt_tr_flat.jl")
include("Trust-Region/qst_qmt_tr_hybrid.jl")
include("Trust-Region/qst_qmt_tr_hybrid_cholesky.jl")

include("Trust-Region/qst_qmt_tr_hybrid_LBFGS.jl")
include("Trust-Region/qst_qmt_tr_hybrid_sphere.jl")

include("qst_sdp.jl")
include("qst_linear_inversion.jl")
include("qst_pgd.jl")

end

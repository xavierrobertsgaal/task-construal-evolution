using Distributions
using QuadGK

# Poissonized max-selection distribution for arbitrary Distributions.jl dists.
# Assumes:
# - dists::Vector{<:Distribution}
# - probs::Vector{Float64} (already normalized however you want)
# - K::Float64
# - continuous dists (ties have prob 0)
function max_k_dist_poisson(
    dists::AbstractVector{<:Distribution},
    probs::AbstractVector{Float64},
    K::Float64;
    rtol::Float64 = 1e-9,
    atol::Float64 = 0.0,
    normalize::Bool = true,
)

    λ = K .* probs

    a = minimum(minimum.(dists))
    b = maximum(maximum.(dists))

    @assert (b - a) > 1e-12 "Interval [a, b] must be non-degenerate. Did you set σ=0?"

    res = zeros(Float64, length(dists))

    function f!(out::Vector{Float64}, x::Float64)
        # S(x) = Σ_j λ_j * P(X_j > x)
        S = sum(λ .* ccdf.(dists, x))
        w = exp(-S)
        out .= (λ .* pdf.(dists, x)) .* w
        return out
    end

    QuadGK.quadgk!(f!, res, a, b; rtol=rtol, atol=atol)

    if normalize
        res ./= (1.0 - exp(-K))  # condition on N>0
    end

    return res
end

# %% --------

mus   = [0.0, 1.0, 1.1]
sigmas = [1.0, 1.0, 1.0]
dists = Normal.(mus, sigmas)

probs = [0.2, 0.5, 0.3]      # sampling probabilities
K = 5.0

max_k_dist_poisson(dists, probs, K)

# %% --------
# Test:
# fitness = Float64[
#     5 5  # normal
#     9 4  # advantage rare task
#     1 6  # disadvantage rare task
# ]

# task_probs = [0.2, 0.8]
# σ_fitness = 0.01
# fitness_dists = map(eachrow(fitness)) do row
#     MixtureModel(Normal.(row, σ_fitness), task_probs)
# end

# freq = ones(3) ./ 3
# K = 10.  # *expected* number of teachers
# max_k_dist_poisson(dists, freq, K)

include("max_k.jl")

using Distributions
using StatsBase

function empirical_max_k_dist(vals, probs, k; N=1_000_000)
    d = Categorical(probs)

    out = zeros(Int, length(vals))
    for _ in 1:N
        sampled = rand(d, k)
        max_val = maximum(vals[sampled])
        candidates = filter(sampled) do i
            vals[i] == max_val
        end
        choice = rand(candidates)
        out[choice] += 1
    end
    out ./ N
end

using Random
for _ in 1:50
    Random.seed!(42)
    k = rand(2:10)
    vals = rand(1:5, 10)
    probs = rand(10)
    probs ./= sum(probs)

    ana = max_k_dist(vals, probs, k)
    @assert sum(ana) ≈ 1

    emp = empirical_max_k_dist(vals, probs, k)

    @assert all(isapprox.(ana, emp; atol=1e-3))
end

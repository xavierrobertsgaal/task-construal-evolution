"""
    max_k_dist(vals, probs, k)

Compute probability each index `i` has the maximum value out of `k` samples, random tie-breaking.

Arguments:
- `vals::AbstractVector{T}` (comparable)
- `probs::AbstractVector{Float64}`
- `k::Integer` (k >= 1)

Returns `Vector{Float64}` of length `length(vals)` with selection probabilities.
"""
function max_k_dist(vals::AbstractVector{T}, probs::AbstractVector{Float64}, k::Integer) where T
    @assert length(vals) == length(probs)
    @assert k >= 1
    @assert sum(probs) ≈ 1

    n = length(vals)

    # order indices by vals descending
    order = sortperm(vals; rev=true)  # one allocation but efficient
    out = zeros(Float64, n)

    p_greater = 0.0
    i = 1
    while i <= n
        # find group i:j with equal value val_group
        val_group = vals[order[i]]
        j = i
        while j <= n && vals[order[j]] == val_group
            j += 1
        end
        j -= 1

        # compute total prob mass for this value/group
        prob_group = 0.0
        for t in i:j
            prob_group += probs[order[t]]
        end

        if prob_group > 0.0
            # clamp the base probabilities into [0,1] to avoid tiny negative due to fp error
            a_base = max(0.0, 1.0 - p_greater)
            b_base = max(0.0, 1.0 - p_greater - prob_group)

            # compute probabilities raised to k (clamp base==0 => power 0)
            a = (a_base == 0.0) ? 0.0 : a_base^k
            b = (b_base == 0.0) ? 0.0 : b_base^k

            mass_v = a - b
            if mass_v != 0.0
                inv = mass_v / prob_group
                for t in i:j
                    idx = order[t]
                    out[idx] = probs[idx] * inv
                end
            end
        end

        p_greater += prob_group
        i = j + 1
    end

    return out
end

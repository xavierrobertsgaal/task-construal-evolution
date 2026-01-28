"""
Inference Methods for Cultural Transmission
============================================

This module provides approximation methods for computing edge utilities/benefits
in cultural transmission models. The inference is separated from the model
definition to allow different approximation strategies:

- MeanFieldApprox: Coordinate descent with Monte Carlo sampling
- (Future: Structured VI, non-Gaussian VI, etc.)

The key abstraction: all inference methods compute a matrix of edge benefits
that can then be aggregated by different transmission models.
"""

using Statistics
using Random
using Base.Threads

export InferenceMethod, MeanFieldApprox, EnumerativeInference
export estimate_edge_benefits, estimate_construal_fitness, avg_journey_cost

# ============================================================================
# ABSTRACT TYPE
# ============================================================================

"""
Abstract type for inference methods.
All inference methods should implement `estimate_edge_benefits`.
"""
abstract type InferenceMethod end

# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

"""
    avg_journey_cost(construal_bits, full_graph, full_edges, edge_costs,
                     tasks, task_probs, planner, cost_per_node) -> Float64

Compute average journey cost for a construal over all tasks.
"""
function avg_journey_cost(construal_bits, full_graph, full_edges, edge_costs,
                          tasks, task_probs, planner::Symbol, cost_per_node::Float64)
    cg = subgraph(construal_bits, nv(full_graph), full_edges)
    total = 0.0
    for (task, prob) in zip(tasks, task_probs)
        prob == 0 && continue
        start, goal = task
        cost = execute_journey(cg, full_graph, start, goal, edge_costs, planner, cost_per_node)
        total += cost * prob
    end
    return total
end

# ============================================================================
# MEAN-FIELD INFERENCE
# ============================================================================

"""
Mean-field inference via coordinate descent with Monte Carlo sampling.

Samples K construals from the current edge probability distribution,
then computes the benefit of each edge for each sample.

benefit(e | sample k) = cost(without e) - cost(with e)

Positive benefit means the edge reduces journey cost (helpful).

Parameters:
- n_samples: Number of construals to sample (K)
"""
struct MeanFieldApprox <: InferenceMethod
    n_samples::Int
end

MeanFieldApprox(; n_samples::Int=20) = MeanFieldApprox(n_samples)

"""
    estimate_edge_benefits(inference::MeanFieldInference, edge_probs,
                           full_graph, full_edges, edge_costs,
                           tasks, task_probs, planner, cost_per_node)
                           -> (benefits::Matrix{Float64}, base_costs::Vector{Float64})

Estimate edge benefits using mean-field coordinate descent.

Returns:
- benefits: Matrix of size (n_edges, K) where benefits[e, k] is the 
            benefit of edge e given sample k's other edges
- base_costs: Vector of size K with the cost of each sampled construal

The benefit is defined as: cost(without e) - cost(with e)
Positive = edge is helpful (reduces cost)
"""
function estimate_edge_benefits(inference::MeanFieldApprox, edge_probs::Vector{Float64},
                                 full_graph, full_edges, edge_costs,
                                 tasks, task_probs, planner::Symbol, cost_per_node::Float64)
    K = inference.n_samples
    n_edge = length(edge_probs)
    
    # Sample K construals (done sequentially before parallelization)
    # Thread safety: rand() uses task-local RNG (thread-safe in Julia 1.7+)
    bases = [BitVector(rand(n_edge) .< edge_probs) for _ in 1:K]
    
    # Compute base costs (parallelized)
    # Thread safety: Each thread writes to a different index base_costs[k]
    base_costs = Vector{Float64}(undef, K)
    @threads for k in 1:K
        base_costs[k] = avg_journey_cost(bases[k], full_graph, full_edges, edge_costs,
                                          tasks, task_probs, planner, cost_per_node)
    end
    
    # Compute benefits for each edge (parallelized)
    # Parallelize over all (edge, sample) pairs for better load balancing
    # Thread safety: Each thread writes to a different index benefits[e, k]
    benefits = zeros(n_edge, K)
    
    # Create list of all (edge, sample) pairs
    tasks_list = [(e, k) for e in 1:n_edge for k in 1:K]
    
    @threads for (e, k) in tasks_list
        # Flip edge e (read-only access to bases[k], safe)
        flipped = copy(bases[k])
        flipped[e] = !flipped[e]
        flipped_cost = avg_journey_cost(flipped, full_graph, full_edges, edge_costs,
                                         tasks, task_probs, planner, cost_per_node)
        
        # Benefit = cost(without e) - cost(with e)
        # Thread safety: Each thread writes to unique index benefits[e, k]
        if bases[k][e]  # base has edge, flipped doesn't
            benefits[e, k] = flipped_cost - base_costs[k]
        else  # base doesn't have edge, flipped does
            benefits[e, k] = base_costs[k] - flipped_cost
        end
    end
    
    return benefits, base_costs
end

"""
    mean_benefits(benefits::Matrix{Float64}) -> Vector{Float64}

Compute mean benefit for each edge across samples.
"""
mean_benefits(benefits::Matrix{Float64}) = vec(mean(benefits, dims=2))

"""
    count_threshold_exceedances(benefits::Matrix{Float64}, threshold::Float64)
                                -> (count_above::Vector{Int}, count_below::Vector{Int})

Count how many samples exceed threshold (for pedagogical model).
Returns counts of samples where benefit > threshold and benefit > -threshold.
"""
function count_threshold_exceedances(benefits::Matrix{Float64}, threshold::Float64)
    n_edge, K = size(benefits)
    count_keep = zeros(Int, n_edge)  # benefit > -threshold (keep edge)
    count_add = zeros(Int, n_edge)   # benefit > +threshold (add edge)
    
    for e in 1:n_edge
        for k in 1:K
            if benefits[e, k] > -threshold
                count_keep[e] += 1
            end
            if benefits[e, k] > threshold
                count_add[e] += 1
            end
        end
    end
    
    return count_keep, count_add
end

# ============================================================================
# ENUMERATIVE INFERENCE
# ============================================================================

"""
Enumerative inference that computes fitness for all possible construals.

For simplified graphs with few variable edges (e.g., 3 shortcut edges = 8 construals),
we can enumerate all construals and compute exact fitness values.

Parameters:
- Uses single-shot planning (execute_journey_single_plan) to match analytical model
"""
struct EnumerativeInference <: InferenceMethod
end

"""
    estimate_construal_fitness(inference::EnumerativeInference, main_path_mask, shortcut_mask,
                                full_graph, full_edges, edge_costs,
                                tasks, task_probs, planner, cost_per_node)
                                -> (construals::Vector{BitVector}, costs::Vector{Float64})

Enumerate all valid construals and compute average journey cost for each.

Returns:
- construals: All valid construals (main path + combinations of shortcut edges)
- costs: Average journey cost for each construal (used for softmax selection with β=1)
"""
function estimate_construal_fitness(inference::EnumerativeInference,
                                    main_path_mask::BitVector, shortcut_mask::BitVector,
                                    full_graph, full_edges, edge_costs,
                                    tasks, task_probs, planner::Symbol, cost_per_node::Float64;
                                    scale::Float64=1.0)  # Not used, kept for compatibility
    n_edges = length(full_edges)
    
    # Enumerate all construals
    construals = enumerate_construals(main_path_mask, shortcut_mask, n_edges)
    
    # Compute costs for each construal
    costs = Vector{Float64}(undef, length(construals))
    
    @threads for i in eachindex(construals)
        construal = construals[i]
        construal_graph = subgraph(construal, nv(full_graph), full_edges)
        
        # Compute average journey cost using single-shot planning
        total_cost = 0.0
        for (task, prob) in zip(tasks, task_probs)
            prob == 0 && continue
            start, goal = task
            cost = execute_journey_single_plan(construal_graph, start, goal, edge_costs, cost_per_node)
            total_cost += cost * prob
        end
        
        # Store cost directly (will use softmax with β=1 in selection)
        costs[i] = total_cost
    end
    
    return construals, costs
end

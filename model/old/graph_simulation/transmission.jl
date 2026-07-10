"""
Cultural Transmission Models
============================

This module defines transmission models that determine how task construals
are passed between generations.

Models:
1. SelectionModel: Edges with higher benefit are more likely to survive
2. PedagogicalModel: Agents keep edges unless harmful, add only if helpful

Both models use an InferenceMethod (from inference.jl) to estimate edge benefits,
then apply model-specific aggregation rules.
"""

using Statistics
using Random

export SelectionModel, PedagogicalModel
export evolve!, run_evolution, EvolutionHistory
export analyze_edge_retention, final_edge_probs

# ============================================================================
# EVOLUTION HISTORY
# ============================================================================

"""
Container for tracking evolution history with per-edge probabilities.

Tracks three edge categories:
- backbone: main path edges (should be retained)
- shortcut: beneficial off-backbone edges (should be retained)
- trap: harmful detour edges (should be dropped)
"""
struct EvolutionHistory
    generations::Vector{Int}
    edge_probs::Vector{Vector{Float64}}
    backbone_retention::Vector{Float64}
    shortcut_retention::Vector{Float64}
    entry_retention::Vector{Float64}
    continuation_retention::Vector{Float64}
    total_edges::Vector{Float64}
end

function EvolutionHistory(backbone_mask::BitVector, shortcut_mask::BitVector, entry_mask::BitVector, continuation_mask::BitVector)
    EvolutionHistory(Int[], Vector{Float64}[], Float64[], Float64[], Float64[], Float64[], Float64[])
end

function record!(history::EvolutionHistory, gen::Int, edge_probs::Vector{Float64}, 
                 backbone_mask::BitVector, shortcut_mask::BitVector, entry_mask::BitVector, continuation_mask::BitVector)
    push!(history.generations, gen)
    push!(history.edge_probs, copy(edge_probs))
    push!(history.backbone_retention, mean(edge_probs[backbone_mask]))
    
    # Shortcuts are non-backbone edges marked as shortcuts
    if any(shortcut_mask)
        push!(history.shortcut_retention, mean(edge_probs[shortcut_mask]))
    else
        push!(history.shortcut_retention, 0.0)
    end
    
    # Entry edges: connect backbone to detour (purple, 0.6 cost)
    if any(entry_mask)
        push!(history.entry_retention, mean(edge_probs[entry_mask]))
    else
        push!(history.entry_retention, 0.0)
    end
    
    # Continuation edges: within detour paths (red, 2.0 cost)
    if any(continuation_mask)
        push!(history.continuation_retention, mean(edge_probs[continuation_mask]))
    else
        push!(history.continuation_retention, 0.0)
    end
    
    push!(history.total_edges, sum(edge_probs))
end

function final_edge_probs(history::EvolutionHistory)
    isempty(history.edge_probs) ? Float64[] : history.edge_probs[end]
end

function analyze_edge_retention(history::EvolutionHistory, full_edges, edge_costs; 
                                 threshold_high::Float64=0.8, threshold_low::Float64=0.2)
    probs = final_edge_probs(history)
    isempty(probs) && return (retained=[], dropped=[], uncertain=[])
    
    retained = [(i, full_edges[i], edge_costs[full_edges[i]], probs[i]) 
                for i in 1:length(probs) if probs[i] >= threshold_high]
    dropped = [(i, full_edges[i], edge_costs[full_edges[i]], probs[i])
               for i in 1:length(probs) if probs[i] <= threshold_low]
    uncertain = [(i, full_edges[i], edge_costs[full_edges[i]], probs[i])
                 for i in 1:length(probs) if threshold_low < probs[i] < threshold_high]
    
    sort!(retained, by=x->-x[4])
    sort!(dropped, by=x->x[4])
    sort!(uncertain, by=x->-x[4])
    
    return (retained=retained, dropped=dropped, uncertain=uncertain)
end

# ============================================================================
# SELECTION MODEL
# ============================================================================

"""
Selection-based cultural transmission.

Edges with higher benefit (cost reduction) are more likely to survive.
Update rule: p'_e = sigmoid(mean_benefit / scale)

Parameters:
- scale: Temperature for sigmoid (smaller = stronger selection)
- mutation_rate: Probability of bitflip mutation
- mutation_type: :bitflip or :drift
"""
struct SelectionModel
    scale::Float64
    mutation_rate::Float64
    mutation_type::Symbol
end

SelectionModel(; scale::Float64=10.0, mutation_rate::Float64=0.05, mutation_type::Symbol=:bitflip) =
    SelectionModel(scale, mutation_rate, mutation_type)

"""
Apply selection update given precomputed benefits.

Note: Selection only acts on edges that have measurable benefits. If an edge
is never used by the planner (e.g., trap edges avoided by bestfirst), its
benefit will be near zero, so selection won't strongly favor or disfavor it.
The mutation floor (μ) prevents probabilities from going below μ or above 1-μ.
"""
function update_probs(model::SelectionModel, edge_probs::Vector{Float64}, 
                      benefits::Matrix{Float64})
    # Aggregate: sigmoid of mean benefit
    # If mean_ben ≈ 0 (edge not used), sigmoid(0) = 0.5, so prob stays ~0.5
    # If mean_ben < 0 (edge harmful), sigmoid pushes prob toward 0
    # If mean_ben > 0 (edge helpful), sigmoid pushes prob toward 1
    mean_ben = vec(mean(benefits, dims=2))
    new_probs = 1.0 ./ (1.0 .+ exp.(-mean_ben ./ model.scale))
    
    # Mutation
    μ = model.mutation_rate
    if model.mutation_type == :bitflip
        # Mutation formula: p' = p * (1 - 2μ) + μ
        # This ensures floor of μ and ceiling of 1-μ
        # This prevents edges from being completely eliminated, which may
        # explain why trap edges don't go to 0 even under selection
        new_probs .= new_probs .* (1 - 2μ) .+ μ
        clamp!(new_probs, μ, 1.0 - μ)
    else  # :drift
        new_probs .= (1 - μ) .* new_probs .+ μ * 0.5
    end
    
    return new_probs
end

# ============================================================================
# PEDAGOGICAL MODEL
# ============================================================================

"""
Pedagogical cultural transmission.

Agents reason about their construal:
- Keep edge if benefit > -threshold (not clearly harmful)
- Add edge if benefit > +threshold (clearly helpful)

Update rule: p'_e = p_e × P(keep) + (1-p_e) × P(add)

Parameters:
- threshold: τ for keep/add decisions (in cost units)
- learning_rate: Blending rate with current population
"""
struct PedagogicalModel
    threshold::Float64
    learning_rate::Float64
end

PedagogicalModel(; threshold::Float64=5.0, learning_rate::Float64=0.5) =
    PedagogicalModel(threshold, learning_rate)

"""
Apply pedagogical update given precomputed benefits.
"""
function update_probs(model::PedagogicalModel, edge_probs::Vector{Float64},
                      benefits::Matrix{Float64})
    n_edge, K = size(benefits)
    τ = model.threshold
    
    transmission_probs = zeros(n_edge)
    for e in 1:n_edge
        count_keep = 0
        count_add = 0
        for k in 1:K
            if benefits[e, k] > -τ
                count_keep += 1
            end
            if benefits[e, k] > τ
                count_add += 1
            end
        end
        # p'_e = p_e × P(keep) + (1-p_e) × P(add)
        transmission_probs[e] = edge_probs[e] * (count_keep / K) + 
                                (1 - edge_probs[e]) * (count_add / K)
    end
    
    # Blend with learning rate
    new_probs = (1 - model.learning_rate) .* edge_probs .+ model.learning_rate .* transmission_probs
    
    return new_probs
end

# ============================================================================
# UNIFIED EVOLUTION INTERFACE
# ============================================================================

"""
    evolve!(model, inference, edge_probs, full_graph, full_edges, edge_costs,
            tasks, task_probs, planner, cost_per_node) -> new_edge_probs

One generation of evolution using the specified model and inference method.
"""
function evolve!(model::Union{SelectionModel, PedagogicalModel},
                 inference::InferenceMethod,
                 edge_probs::Vector{Float64},
                 full_graph, full_edges, edge_costs,
                 tasks, task_probs, planner::Symbol, cost_per_node::Float64)
    # Step 1: Estimate benefits using inference method
    benefits, _ = estimate_edge_benefits(inference, edge_probs, full_graph, full_edges,
                                          edge_costs, tasks, task_probs, planner, cost_per_node)
    
    # Step 2: Apply model-specific update rule
    return update_probs(model, edge_probs, benefits)
end

"""
    run_evolution(model, inference, full_graph, full_edges, edge_costs, tasks, task_probs;
                  planner, cost_per_node, n_gen, backbone_mask, shortcut_mask, initial_edge_probs, verbose) -> (final_probs, history)

Run cultural evolution with the specified model and inference method.

Parameters:
- cost_per_node: Cost per node expanded during planning
- initial_edge_probs: Initial edge probabilities (default 0.5, can be marginalized if convergence robust)
"""
function run_evolution(model::Union{SelectionModel, PedagogicalModel},
                        inference::InferenceMethod,
                        full_graph, full_edges, edge_costs, tasks, task_probs;
                        planner::Symbol=:bestfirst_fwd, 
                        cost_per_node::Float64=0.1, 
                        n_gen::Int=80, 
                        backbone_mask::BitVector,
                        shortcut_mask::BitVector=falses(length(full_edges)),
                        entry_mask::BitVector=falses(length(full_edges)),
                        continuation_mask::BitVector=falses(length(full_edges)),
                        initial_edge_probs::Float64=0.5,
                        verbose::Bool=false)
    n_edge = length(full_edges)
    edge_probs = fill(initial_edge_probs, n_edge)
    
    history = EvolutionHistory(backbone_mask, shortcut_mask, entry_mask, continuation_mask)
    record!(history, 0, edge_probs, backbone_mask, shortcut_mask, entry_mask, continuation_mask)
    
    model_name = model isa SelectionModel ? "Selection" : "Pedagogical"
    
    for gen in 1:n_gen
        edge_probs = evolve!(model, inference, edge_probs, full_graph, full_edges, edge_costs,
                              tasks, task_probs, planner, cost_per_node)
        
        record!(history, gen, edge_probs, backbone_mask, shortcut_mask, entry_mask, continuation_mask)
        
        if verbose && gen % (n_gen ÷ 4) == 0
            backbone = round(mean(edge_probs[backbone_mask]) * 100, digits=1)
            entry = any(entry_mask) ? round(mean(edge_probs[entry_mask]) * 100, digits=1) : 0.0
            continuation = any(continuation_mask) ? round(mean(edge_probs[continuation_mask]) * 100, digits=1) : 0.0
            shortcut = any(shortcut_mask) ? round(mean(edge_probs[shortcut_mask]) * 100, digits=1) : 0.0
            println("  [$model_name] Gen $gen: backbone=$(backbone)%, shortcut=$(shortcut)%, entry=$(entry)%, continuation=$(continuation)%")
        end
    end
    
    return edge_probs, history
end

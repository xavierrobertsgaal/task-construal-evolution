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

export SelectionModel, PedagogicalModel, ConstrualSelectionModel
export evolve!, run_evolution, run_evolution_construal, EvolutionHistory
export analyze_edge_retention, final_edge_probs, update_construal_probs, update_construal_probs_selection_only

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
- mutation_rate: Probability of bitflip mutation (with floor/ceiling at μ and 1-μ)
"""
struct SelectionModel
    scale::Float64
    mutation_rate::Float64
end

SelectionModel(; scale::Float64=10.0, mutation_rate::Float64=0.05) =
    SelectionModel(scale, mutation_rate)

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
    
    # Mutation: bitflip with mutation floor/ceiling
    # Formula: p' = p * (1 - 2μ) + μ
    # This ensures floor of μ and ceiling of 1-μ
    μ = model.mutation_rate
    new_probs .= new_probs .* (1 - 2μ) .+ μ
    clamp!(new_probs, μ, 1.0 - μ)
    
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
# CONSTRUAL-LEVEL SELECTION MODEL
# ============================================================================

"""
Construal-level selection using Wright-Fisher evolution.

Operates on probability distribution over construals (not edges).
Selection: p_construal(t+1) ∝ p_construal(t) × fitness
Mutation: Mix with uniform distribution

Parameters:
- mutation_rate: Probability of mutation (mixing with uniform)
"""
struct ConstrualSelectionModel
    mutation_rate::Float64
end

ConstrualSelectionModel(; mutation_rate::Float64=0.05) = ConstrualSelectionModel(mutation_rate)

"""
    update_construal_probs(old_probs::Vector{Float64}, fitness::Vector{Float64}, 
                          construals::Vector{BitVector}, μ::Float64)

Wright-Fisher update for construal probabilities with independent edge mutations.

Models an infinite population where:
1. Selection: proportion with construal i after selection ∝ old_probs[i] × fitness[i]
2. Mutation: Each edge mutates independently with probability μ

Process:
- Step 1 (Selection): For each construal i, compute post-selection proportion
    p'_i = (p_i × fitness_i) / Σ_j (p_j × fitness_j)
  
- Step 2 (Mutation): For each target construal j, compute probability after mutation
    p''_j = Σ_i [p'_i × P(mutate construal i → construal j)]
  where P(mutate i→j) = ∏_edges [if edge matches: (1-μ), else: μ]

This captures the idea that:
- Selection operates at the construal level (fitness of entire construal)
- Mutation operates at the edge level (each edge mutates independently)

Returns normalized probability distribution over construals.
"""
function update_construal_probs(old_probs::Vector{Float64}, costs::Vector{Float64}, 
                                construals::Vector{BitVector}, shortcut_mask::BitVector, μ::Float64)
    n_construals = length(construals)
    
    # Step 1: Wright-Fisher selection with softmax fitness (inverse temperature β=1)
    # p'_i = (p_i × fitness_i) / Σ_j (p_j × fitness_j)
    # where fitness_i = exp(-β × cost_i) with β=1
    fitness = exp.(-costs)  # β=1, so exp(-1 × cost)
    post_selection = old_probs .* fitness
    total_fitness = sum(post_selection)
    if total_fitness ≈ 0.0
        # If all fitness values are ~0, use uniform
        post_selection = fill(1.0 / n_construals, n_construals)
    else
        post_selection ./= total_fitness
    end
    
    # Step 2: Mutation - for each target construal, sum over source construals
    # Only shortcut edges mutate; main path edges are fixed
    # Each shortcut edge mutates independently: if it matches, prob (1-μ); if differs, prob μ
    new_probs = zeros(Float64, n_construals)
    shortcut_indices = findall(shortcut_mask)
    
    for (to_idx, to_construal) in enumerate(construals)
        # Probability of reaching target construal = sum over all source construals
        prob_to = 0.0
        for (from_idx, from_construal) in enumerate(construals)
            source_prob_after_selection = post_selection[from_idx]
            
            # Compute probability of mutating from `from_construal` to `to_construal`
            # Only consider shortcut edges (main path edges are fixed and always match)
            mutation_prob = 1.0
            for edge_idx in shortcut_indices
                if to_construal[edge_idx] == from_construal[edge_idx]
                    # Edge stays the same: prob (1-μ)
                    mutation_prob *= (1 - μ)
                else
                    # Edge flips: prob μ
                    mutation_prob *= μ
                end
            end
            
            # Contribution from this source: post-selection prob × mutation prob
            prob_to += source_prob_after_selection * mutation_prob
        end
        new_probs[to_idx] = prob_to
    end
    
    # Should already be normalized, but ensure it
    new_probs ./= sum(new_probs)
    
    return new_probs
end

"""
    update_construal_probs_selection_only(old_probs::Vector{Float64}, costs::Vector{Float64})

Wright-Fisher selection step only (no mutation).

Computes: p'_i = (p_i × fitness_i) / Σ_j (p_j × fitness_j)
where fitness_i = exp(-cost_i)

Used when mutation is applied at the edge level after construal-level selection.
"""
function update_construal_probs_selection_only(old_probs::Vector{Float64}, costs::Vector{Float64})
    n_construals = length(old_probs)
    
    # Wright-Fisher selection with softmax fitness (inverse temperature β=1)
    fitness = exp.(-costs)
    post_selection = old_probs .* fitness
    total_fitness = sum(post_selection)
    
    if total_fitness ≈ 0.0
        # If all fitness values are ~0, use uniform
        return fill(1.0 / n_construals, n_construals)
    else
        return post_selection ./ total_fitness
    end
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

Run cultural evolution with the specified model and inference method (edge-level).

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

"""
    run_evolution_construal(model::ConstrualSelectionModel, inference::EnumerativeInference,
                            main_path_mask, shortcut_mask, full_graph, full_edges, edge_costs,
                            tasks, task_probs; planner, cost_per_node, n_gen, scale, verbose)
                            -> (final_construal_probs, history)

Run cultural evolution at the construal level using enumerative fitness.

Parameters:
- main_path_mask: Edges that must be in all construals
- shortcut_mask: Edges that can vary
- cost_per_node: Cost per node expanded during planning
- scale: Temperature parameter for fitness function (exp(-cost/scale))
- initial_construal_probs: Initial probability distribution over construals (default: uniform)
"""
function run_evolution_construal(model::ConstrualSelectionModel,
                                 inference::EnumerativeInference,
                                 main_path_mask::BitVector, shortcut_mask::BitVector,
                                 full_graph, full_edges, edge_costs, tasks, task_probs;
                                 planner::Symbol=:bestfirst_fwd,
                                 cost_per_node::Float64=0.1,
                                 n_gen::Int=80,
                                 scale::Float64=1.0,  # Not used (softmax with β=1), kept for compatibility
                                 initial_construal_probs::Vector{Float64}=Float64[],
                                 initial_state::Symbol=:uniform,  # :uniform or :full
                                 verbose::Bool=false)
    # Enumerate all construals and compute costs (for softmax selection)
    construals, costs = estimate_construal_fitness(inference, main_path_mask, shortcut_mask,
                                                    full_graph, full_edges, edge_costs,
                                                    tasks, task_probs, planner, cost_per_node;
                                                    scale=scale)
    
    n_construals = length(construals)
    
    # Initialize distribution based on initial_state
    if !isempty(initial_construal_probs)
        construal_probs = copy(initial_construal_probs)
    elseif initial_state == :full
        # Find the construal with all shortcut edges included (full construal)
        full_construal_idx = findfirst(c -> all(c[shortcut_mask]), construals)
        if full_construal_idx === nothing
            @warn "No full construal found (all shortcut edges), defaulting to uniform"
            construal_probs = fill(1.0 / n_construals, n_construals)
        else
            construal_probs = zeros(Float64, n_construals)
            construal_probs[full_construal_idx] = 1.0
        end
    else  # :uniform
        construal_probs = fill(1.0 / n_construals, n_construals)
    end
    
    # Create history (convert construal probs to edge probs for compatibility)
    n_edge = length(full_edges)
    edge_probs_from_construals = [sum(construal_probs[i] * construals[i][e] for i in 1:n_construals) 
                                   for e in 1:n_edge]
    
    # Use main_path_mask as backbone_mask for history recording (main_path is always included)
    backbone_mask = main_path_mask
    entry_mask = falses(n_edge)
    continuation_mask = falses(n_edge)
    
    history = EvolutionHistory(backbone_mask, shortcut_mask, entry_mask, continuation_mask)
    record!(history, 0, edge_probs_from_construals, backbone_mask, shortcut_mask, entry_mask, continuation_mask)
    
    if verbose
        println("  Construal costs: ", [round(c, digits=2) for c in costs])
        println("  Cost range: ", round(minimum(costs), digits=2), " to ", round(maximum(costs), digits=2))
        println("  Softmax weights (exp(-cost)): ", [round(exp(-c), digits=6) for c in costs])
        println("  Initial construal probs: ", [round(p, digits=3) for p in construal_probs])
    end
    
    for gen in 1:n_gen
        # Step 1: Selection at construal level
        construal_probs = update_construal_probs_selection_only(construal_probs, costs)
        
        # Step 2: Convert to edge probabilities
        edge_probs_from_construals = [sum(construal_probs[i] * construals[i][e] for i in 1:n_construals) 
                                       for e in 1:n_edge]
        
        # Step 3: Apply mutation at edge level (only shortcut edges)
        # Mutation formula: p' = p * (1 - 2μ) + μ
        # This ensures floor of μ and ceiling of 1-μ
        μ = model.mutation_rate
        for e_idx in findall(shortcut_mask)
            edge_probs_from_construals[e_idx] = edge_probs_from_construals[e_idx] * (1 - 2μ) + μ
            edge_probs_from_construals[e_idx] = clamp(edge_probs_from_construals[e_idx], μ, 1.0 - μ)
        end
        
        # Step 4: Convert back to construal probabilities for next generation
        # This is needed because we need construal_probs for the next selection step
        # We reconstruct construal probs from edge probs by finding the construal that best matches
        # Actually, we can't perfectly reconstruct, so we use a different approach:
        # Update construal probs based on how well each construal matches the edge probs
        # But wait - we need construal_probs for selection. Let me think...
        # Actually, we should keep track of both. But for now, let's update construal_probs
        # to be consistent with the edge_probs (weighted by how well each construal matches)
        for (i, construal) in enumerate(construals)
            # Probability of this construal = product of edge probabilities
            # For edges in construal: use edge_prob, for edges not in construal: use 1 - edge_prob
            prob = 1.0
            for e_idx in findall(shortcut_mask)
                if construal[e_idx]
                    prob *= edge_probs_from_construals[e_idx]
                else
                    prob *= (1.0 - edge_probs_from_construals[e_idx])
                end
            end
            # Main path edges are always included, so they contribute 1.0
            construal_probs[i] = prob
        end
        # Normalize
        construal_probs ./= sum(construal_probs)
        
        record!(history, gen, edge_probs_from_construals, backbone_mask, shortcut_mask, entry_mask, continuation_mask)
        
        if verbose && gen % (n_gen ÷ 4) == 0
            shortcut_prob = mean(edge_probs_from_construals[shortcut_mask])
            best_construal_idx = argmax(construal_probs)
            best_cost = costs[best_construal_idx]
            worst_construal_idx = argmin(construal_probs)
            worst_cost = costs[worst_construal_idx]
            println("  [ConstrualSelection] Gen $gen: shortcut=$(round(shortcut_prob*100, digits=1))%")
            println("    Best construal: cost=$(round(best_cost, digits=2)), prob=$(round(construal_probs[best_construal_idx], digits=3))")
            println("    Worst construal: cost=$(round(worst_cost, digits=2)), prob=$(round(construal_probs[worst_construal_idx], digits=3))")
            println("    Construal probs: ", [round(p, digits=3) for p in construal_probs])
        end
    end
    
    return construal_probs, history
end

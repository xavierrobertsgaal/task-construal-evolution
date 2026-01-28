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
export has_construal_level, full_construal_retention_at

# ============================================================================
# EVOLUTION HISTORY
# ============================================================================

"""
Container for tracking evolution history.

Edge-level (non-enumerative): state is edge_probs per generation; retention vectors
are stored directly.

Construal-level (enumerative): state is construal_probs per generation plus a lookup
construals (construal i -> edges). edge_probs and retention are derived and stored
so existing consumers work unchanged. Full construal retention is derived via
full_construal_retention_at(history, gen_idx).
"""
mutable struct EvolutionHistory
    generations::Vector{Int}
    edge_probs::Vector{Vector{Float64}}
    backbone_retention::Vector{Float64}
    shortcut_retention::Vector{Float64}
    entry_retention::Vector{Float64}
    continuation_retention::Vector{Float64}
    total_edges::Vector{Float64}
    construal_probs_history::Vector{Vector{Float64}}  # empty when edge-level
    construals::Vector{BitVector}                     # lookup: construal i -> edges; empty when edge-level
    full_construal_idx::Int                           # index of full construal; 0 when edge-level
end

function EvolutionHistory(backbone_mask::BitVector, shortcut_mask::BitVector, entry_mask::BitVector, continuation_mask::BitVector)
    EvolutionHistory(Int[], Vector{Float64}[], Float64[], Float64[], Float64[], Float64[], Float64[],
                     Vector{Vector{Float64}}[], BitVector[], 0)
end

function record!(history::EvolutionHistory, gen::Int, edge_probs::Vector{Float64},
                 backbone_mask::BitVector, shortcut_mask::BitVector, entry_mask::BitVector, continuation_mask::BitVector;
                 construal_probs::Union{Nothing, Vector{Float64}}=nothing,
                 construals_lookup::Union{Nothing, Vector{BitVector}}=nothing,
                 full_construal_idx::Int=0)
    push!(history.generations, gen)
    push!(history.edge_probs, copy(edge_probs))
    push!(history.backbone_retention, mean(edge_probs[backbone_mask]))
    if any(shortcut_mask)
        push!(history.shortcut_retention, mean(edge_probs[shortcut_mask]))
    else
        push!(history.shortcut_retention, 0.0)
    end
    if any(entry_mask)
        push!(history.entry_retention, mean(edge_probs[entry_mask]))
    else
        push!(history.entry_retention, 0.0)
    end
    if any(continuation_mask)
        push!(history.continuation_retention, mean(edge_probs[continuation_mask]))
    else
        push!(history.continuation_retention, 0.0)
    end
    push!(history.total_edges, sum(edge_probs))
    if construal_probs !== nothing
        push!(history.construal_probs_history, copy(construal_probs))
        if construals_lookup !== nothing && isempty(history.construals)
            append!(history.construals, construals_lookup)
            history.full_construal_idx = full_construal_idx
        end
    end
end

"""True when history was recorded from construal-level evolution (enumerative)."""
has_construal_level(history::EvolutionHistory) = !isempty(history.construal_probs_history)

"""P(full construal) at generation gen_idx; nothing when edge-level or no full construal."""
function full_construal_retention_at(history::EvolutionHistory, gen_idx::Int)
    if !has_construal_level(history) || history.full_construal_idx < 1 || gen_idx > length(history.construal_probs_history)
        return nothing
    end
    return history.construal_probs_history[gen_idx][history.full_construal_idx]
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
Selection-based cultural transmission (edge-level).

Edges with higher benefit (cost reduction) are more likely to survive.
Fitness = exp(benefit * temperature), normalized across edges.

Parameters:
- temperature: Selection strength (higher = stronger selection)
- mutation_rate: Probability of bitflip mutation (with floor/ceiling at μ and 1-μ)
"""
struct SelectionModel
    temperature::Float64
    mutation_rate::Float64
end

SelectionModel(; temperature::Float64=1.0, mutation_rate::Float64=0.05) =
    SelectionModel(temperature, mutation_rate)

"""
Apply selection update given precomputed benefits.

Uses softmax over benefits: P(edge_e) ∝ exp(mean_benefit_e * temperature)
Then applies mutation floor/ceiling.
"""
function update_probs(model::SelectionModel, edge_probs::Vector{Float64}, 
                      benefits::Matrix{Float64})
    mean_ben = vec(mean(benefits, dims=2))
    
    # Softmax selection: higher benefit = higher probability
    fitness = exp.(mean_ben .* model.temperature)
    # Normalize to [0,1] by dividing by max (keeps relative ordering)
    max_fit = maximum(fitness)
    if max_fit > 0
        new_probs = fitness ./ (fitness .+ max_fit)  # maps to (0, 0.5] for typical, higher for beneficial
    else
        new_probs = fill(0.5, length(edge_probs))
    end
    
    # Mutation: bitflip with mutation floor/ceiling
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
                                construals::Vector{BitVector}, shortcut_mask::BitVector, μ::Float64;
                                temperature::Float64=1.0)
    n_construals = length(construals)
    
    # Step 1: Wright-Fisher selection with softmax fitness
    # p'_i = (p_i × fitness_i) / Σ_j (p_j × fitness_j)
    # fitness_i = exp(-cost_i * temperature); higher temperature = stronger selection
    fitness = exp.(-costs .* temperature)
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
                            tasks, task_probs; planner, cost_per_node, n_gen, temperature, verbose)
                            -> (final_construal_probs, history)

Run cultural evolution at the construal level using enumerative fitness.

Parameters:
- main_path_mask: Edges that must be in all construals
- shortcut_mask: Edges that can vary
- cost_per_node: Cost per node expanded during planning
- temperature: Selection strength; higher temperature = stronger selection
- initial_construal_probs: Initial probability distribution over construals (default: uniform)
"""
function run_evolution_construal(model::ConstrualSelectionModel,
                                 inference::EnumerativeInference,
                                 main_path_mask::BitVector, shortcut_mask::BitVector,
                                 full_graph, full_edges, edge_costs, tasks, task_probs;
                                 planner::Symbol=:bestfirst_fwd,
                                 cost_per_node::Float64=0.1,
                                 n_gen::Int=80,
                                 temperature::Float64=1.0,
                                 initial_construal_probs::Vector{Float64}=Float64[],
                                 initial_state::Symbol=:uniform,  # :uniform or :full
                                 verbose::Bool=false)
    # Enumerate all construals and compute costs (for softmax selection)
    construals, costs = estimate_construal_fitness(inference, main_path_mask, shortcut_mask,
                                                    full_graph, full_edges, edge_costs,
                                                    tasks, task_probs, planner, cost_per_node)
    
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
    
    n_edge = length(full_edges)
    full_construal_idx = findfirst(c -> all(c[shortcut_mask]), construals)
    edge_probs_from_construals = [sum(construal_probs[i] * construals[i][e] for i in 1:n_construals) for e in 1:n_edge]
    backbone_mask = main_path_mask
    entry_mask = falses(n_edge)
    continuation_mask = falses(n_edge)
    history = EvolutionHistory(backbone_mask, shortcut_mask, entry_mask, continuation_mask)
    record!(history, 0, edge_probs_from_construals, backbone_mask, shortcut_mask, entry_mask, continuation_mask;
            construal_probs=construal_probs, construals_lookup=construals,
            full_construal_idx=full_construal_idx === nothing ? 0 : full_construal_idx)
    
    if verbose
        println("  Construal costs: ", [round(c, digits=2) for c in costs])
        println("  Cost range: ", round(minimum(costs), digits=2), " to ", round(maximum(costs), digits=2))
        println("  Fitness (exp(-cost*T), T=$temperature): ", [round(exp(-c * temperature), digits=6) for c in costs])
        println("  Initial construal probs: ", [round(p, digits=3) for p in construal_probs])
    end
    
    for gen in 1:n_gen
        construal_probs = update_construal_probs(construal_probs, costs, construals, shortcut_mask, model.mutation_rate; temperature=temperature)
        edge_probs_from_construals = [sum(construal_probs[i] * construals[i][e] for i in 1:n_construals) for e in 1:n_edge]
        record!(history, gen, edge_probs_from_construals, backbone_mask, shortcut_mask, entry_mask, continuation_mask;
                construal_probs=construal_probs, construals_lookup=construals,
                full_construal_idx=full_construal_idx === nothing ? 0 : full_construal_idx)
        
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

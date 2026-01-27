"""
Configuration Module
====================

Defines configuration structures for the cultural evolution simulation.
Separates essential model parameters from nuisance/computational parameters.
"""

"""
    SimulationConfig

Configuration structure for cultural evolution simulation.

Essential Parameters (affect core model behavior):
- n_gen: Number of generations
- budget: Planning algorithm budget (affects benefit estimation quality)
- selection_scale: Temperature for selection sigmoid
- mutation_rate: Mutation probability
- mutation_type: Mutation mechanism (:bitflip or :drift)
- pedagogical_threshold: Threshold τ for keep/add decisions
- pedagogical_learning_rate: Blending rate

Nuisance/Computational Parameters (can often be marginalized or fixed):
- n_seeds: Random seeds for statistical averaging (marginalize over this)
- n_samples: Monte Carlo samples (fix to minimum needed for stability)
- max_steps: Maximum journey steps (fix to high value if rarely hit)
- stuck_penalty: Penalty for getting stuck (normalize relative to cost scale)
- initial_edge_probs: Initial edge probabilities (marginalize if convergence robust)

Graph Parameters (normalized - only ratios matter):
- backbone_cost: Base cost unit (default 1.0, normalization)
- entry_ratio: Entry cost relative to backbone (default 0.6)
- continue_ratio: Continuation cost relative to backbone (default 2.0)
- shortcut_ratio: Shortcut cost relative to backbone (default 1.6)
"""
struct SimulationConfig
    # Essential parameters
    n_gen::Int
    budget::Int
    selection_scale::Float64
    mutation_rate::Float64
    mutation_type::Symbol
    pedagogical_threshold::Float64
    pedagogical_learning_rate::Float64
    
    # Nuisance/computational parameters
    n_seeds::Int
    n_samples::Int
    max_steps::Int
    stuck_penalty::Float64
    initial_edge_probs::Float64
    
    # Graph parameters (normalized)
    backbone_cost::Float64
    entry_ratio::Float64
    continue_ratio::Float64
    shortcut_ratio::Float64
end

"""
    SimulationConfig(; kwargs...)

Create a SimulationConfig with keyword arguments.
Defaults match the original CONFIG values.
"""
function SimulationConfig(;
    # Essential parameters
    n_gen = 20,
    budget = 10,
    selection_scale = 0.2,
    mutation_rate = 0.05,
    mutation_type = :bitflip,
    pedagogical_threshold = 5.0,
    pedagogical_learning_rate = 0.5,
    
    # Nuisance/computational parameters
    n_seeds = 20,
    n_samples = 100,
    max_steps = 100,
    initial_edge_probs = 0.5,
    
    # Graph parameters (normalized)
    backbone_cost = 1.0,
    entry_ratio = 0.6,
    continue_ratio = 2.0,
    shortcut_ratio = 1.6
)
    # Compute normalized stuck_penalty (50× typical cost)
    typical_cost = 10 * backbone_cost  # ~10 backbone edges
    stuck_penalty = 50.0 * typical_cost
    
    return SimulationConfig(
        n_gen, budget,
        selection_scale, mutation_rate, mutation_type,
        pedagogical_threshold, pedagogical_learning_rate,
        n_seeds, n_samples, max_steps, stuck_penalty, initial_edge_probs,
        backbone_cost, entry_ratio, continue_ratio, shortcut_ratio
    )
end

"""
    create_simplified_config(; kwargs...) -> SimulationConfig

Create a simplified configuration with only essential parameters.
Nuisance parameters are fixed to recommended values.

Essential parameters (can be overridden):
- n_gen, budget
- selection_scale, mutation_rate, mutation_type
- pedagogical_threshold, pedagogical_learning_rate
- entry_ratio, continue_ratio, shortcut_ratio

Nuisance parameters (fixed to defaults):
- backbone_cost = 1.0 (normalization)
- n_seeds = 20 (for averaging)
- n_samples = 100 (minimum stable value - adjust if needed)
- max_steps = 100 (high value to avoid hitting limit)
- stuck_penalty = 50.0 (normalized: 50× typical cost)
- initial_edge_probs = 0.5
"""
function create_simplified_config(;
    # Essential parameters
    n_gen = 20,
    budget = 10,
    selection_scale = 0.2,
    mutation_rate = 0.05,
    mutation_type = :bitflip,
    pedagogical_threshold = 5.0,
    pedagogical_learning_rate = 0.5,
    entry_ratio = 0.6,
    continue_ratio = 2.0,
    shortcut_ratio = 1.6,
    # Nuisance parameters (fixed)
    backbone_cost = 1.0,
    n_seeds = 20,
    n_samples = 100,  # Based on sensitivity testing
    max_steps = 100,  # Increased from 30 - rarely hit
    initial_edge_probs = 0.5
)
    return SimulationConfig(;
        n_gen, budget,
        selection_scale, mutation_rate, mutation_type,
        pedagogical_threshold, pedagogical_learning_rate,
        entry_ratio, continue_ratio, shortcut_ratio,
        backbone_cost, n_seeds, n_samples, max_steps, initial_edge_probs
    )
end

"""
    print_parameter_summary(config::SimulationConfig)

Print a summary of parameter classification (essential vs. nuisance).
"""
function print_parameter_summary(config::SimulationConfig)
    println("\n" * "=" ^ 70)
    println("PARAMETER SUMMARY")
    println("=" ^ 70)
    
    println("\nEssential Parameters (affect core model behavior):")
    println("  Evolution: n_gen=$(config.n_gen), budget=$(config.budget)")
    println("  Selection: scale=$(config.selection_scale), mutation_rate=$(config.mutation_rate), type=$(config.mutation_type)")
    println("  Pedagogical: threshold=$(config.pedagogical_threshold), learning_rate=$(config.pedagogical_learning_rate)")
    println("  Graph ratios: entry=$(config.entry_ratio), continue=$(config.continue_ratio), shortcut=$(config.shortcut_ratio)")
    
    println("\nNuisance/Computational Parameters (can be marginalized or fixed):")
    println("  Statistical: n_seeds=$(config.n_seeds) (marginalize over)")
    println("  Computational: n_samples=$(config.n_samples), max_steps=$(config.max_steps)")
    println("  Scaling: stuck_penalty=$(round(config.stuck_penalty, digits=1)) (normalized)")
    println("  Initialization: initial_edge_probs=$(config.initial_edge_probs)")
    println("  Normalization: backbone_cost=$(config.backbone_cost) (fixed to 1.0)")
    
    println("\nSee PARAMETERS.md for detailed classification and recommendations.")
end

"""
    with_config(base::SimulationConfig; kwargs...) -> SimulationConfig

Create a new SimulationConfig by copying base and overriding specified fields.
"""
function with_config(base::SimulationConfig; kwargs...)
    # Get all fields from base
    fields = Dict(
        :n_gen => base.n_gen,
        :budget => base.budget,
        :selection_scale => base.selection_scale,
        :mutation_rate => base.mutation_rate,
        :mutation_type => base.mutation_type,
        :pedagogical_threshold => base.pedagogical_threshold,
        :pedagogical_learning_rate => base.pedagogical_learning_rate,
        :n_seeds => base.n_seeds,
        :n_samples => base.n_samples,
        :max_steps => base.max_steps,
        :initial_edge_probs => base.initial_edge_probs,
        :backbone_cost => base.backbone_cost,
        :entry_ratio => base.entry_ratio,
        :continue_ratio => base.continue_ratio,
        :shortcut_ratio => base.shortcut_ratio,
    )
    
    # Override with kwargs
    for (key, val) in kwargs
        fields[key] = val
    end
    
    return SimulationConfig(; fields...)
end

# Default configuration instance
const DEFAULT_CONFIG = create_simplified_config()

export SimulationConfig, create_simplified_config, print_parameter_summary, with_config, DEFAULT_CONFIG

"""
Configuration Module
====================

Defines configuration structures for the cultural evolution simulation.
Uses type hierarchy to separate graph-specific parameters.
"""

"""
    AbstractSimulationConfig

Abstract base type for simulation configurations.
"""
abstract type AbstractSimulationConfig end

"""
    DetourTrapConfig

Configuration for the detour trap graph (full graph with entry/continuation edges).

Graph-specific parameters:
- entry_ratio: Entry cost relative to backbone (default 0.6)
- continue_ratio: Continuation cost relative to backbone (default 2.0)
- shortcut_ratio: Shortcut cost relative to backbone (default 1.6)
"""
struct DetourTrapConfig <: AbstractSimulationConfig
    # Essential parameters
    n_gen::Int
    cost_per_node::Float64
    selection_temperature::Float64
    mutation_rate::Float64
    pedagogical_threshold::Float64
    pedagogical_learning_rate::Float64
    selection_level::Symbol  # :edge or :construal
    
    # Nuisance/computational parameters
    n_seeds::Int
    n_samples::Int
    max_steps::Int
    stuck_penalty::Float64
    initial_state::Union{Float64, Symbol}  # Float64 for edge-level (probability), :uniform or :full for construal-level
    
    # Graph parameters
    backbone_cost::Float64
    entry_ratio::Float64
    continue_ratio::Float64
    shortcut_ratio::Float64
    
    # Planner selection
    planners::Vector{Symbol}
end

"""
    SimplifiedGraphConfig

Configuration for the simplified graph (main path + shortcut, no entry/continuation edges).

No graph-specific ratio parameters needed.
"""
struct SimplifiedGraphConfig <: AbstractSimulationConfig
    # Essential parameters
    n_gen::Int
    cost_per_node::Float64
    selection_temperature::Float64
    mutation_rate::Float64
    pedagogical_threshold::Float64
    pedagogical_learning_rate::Float64
    selection_level::Symbol  # :edge or :construal
    
    # Nuisance/computational parameters
    n_seeds::Int
    n_samples::Int
    max_steps::Int
    initial_state::Union{Float64, Symbol}  # Float64 for edge-level (probability), :uniform or :full for construal-level
    
    # Graph parameters
    backbone_cost::Float64
    # Note: No stuck_penalty needed - main path is always included, so all goals are reachable
    
    # Planner selection
    planners::Vector{Symbol}
end

"""
    DetourTrapConfig(; kwargs...)

Create a DetourTrapConfig with keyword arguments and defaults.
"""
function DetourTrapConfig(;
    # Essential parameters
    n_gen = 20,
    cost_per_node = 0.1,
    selection_temperature = 5.0,  # matches old scale=0.2: exp(-cost/0.2) = exp(-cost*5)
    mutation_rate = 0.05,
    pedagogical_threshold = 5.0,
    pedagogical_learning_rate = 0.5,
    selection_level = :edge,
    
    # Nuisance/computational parameters
    n_seeds = 20,
    n_samples = 100,
    max_steps = 100,
    initial_state = 0.5,  # Float64 for edge-level (probability), :uniform or :full for construal-level
    
    # Graph parameters
    backbone_cost = 1.0,
    entry_ratio = 0.6,
    continue_ratio = 2.0,
    shortcut_ratio = 1.6,
    stuck_penalty = nothing,
    
    # Planner selection
    planners = [:bestfirst_fwd, :bestfirst_bwd]
)
    # Compute normalized stuck_penalty if not provided (50× typical cost)
    if stuck_penalty === nothing
        typical_cost = 10 * backbone_cost  # ~10 backbone edges
        stuck_penalty = 50.0 * typical_cost
    end
    
    return DetourTrapConfig(
        n_gen, cost_per_node,
        selection_temperature, mutation_rate,
        pedagogical_threshold, pedagogical_learning_rate,
        selection_level,
        n_seeds, n_samples, max_steps, stuck_penalty, initial_state,
        backbone_cost, entry_ratio, continue_ratio, shortcut_ratio,
        planners
    )
end

"""
    SimplifiedGraphConfig(; kwargs...)

Create a SimplifiedGraphConfig with keyword arguments and defaults.

Note: No stuck_penalty parameter - the main path is always included in all construals,
so all goals are reachable and agents never get stuck.
"""
function SimplifiedGraphConfig(;
    # Essential parameters
    n_gen = 20,
    cost_per_node = 0.1,
    selection_temperature = 5.0,  # matches old scale=0.2: exp(-cost/0.2) = exp(-cost*5)
    mutation_rate = 0.05,
    pedagogical_threshold = 5.0,
    pedagogical_learning_rate = 0.5,
    selection_level = :construal,  # Default to construal for simplified graph
    
    # Nuisance/computational parameters
    n_seeds = 20,
    n_samples = 100,
    max_steps = 100,
    initial_state = 0.5,  # Float64 for edge-level (probability), :uniform or :full for construal-level
    
    # Graph parameters
    backbone_cost = 1.0,
    
    # Planner selection
    planners = [:bestfirst_fwd]
)
    return SimplifiedGraphConfig(
        n_gen, cost_per_node,
        selection_temperature, mutation_rate,
        pedagogical_threshold, pedagogical_learning_rate,
        selection_level,
        n_seeds, n_samples, max_steps, initial_state,
        backbone_cost,
        planners
    )
end

"""
    print_parameter_summary(config::AbstractSimulationConfig)

Print a summary of parameter classification (essential vs. nuisance).
"""
function print_parameter_summary(config::AbstractSimulationConfig)
    println("\n" * "=" ^ 70)
    println("PARAMETER SUMMARY")
    println("=" ^ 70)
    
    println("\nEssential Parameters (affect core model behavior):")
    println("  Evolution: n_gen=$(config.n_gen), cost_per_node=$(config.cost_per_node)")
    println("  Selection: temperature=$(config.selection_temperature), mutation_rate=$(config.mutation_rate), level=$(config.selection_level)")
    println("  Pedagogical: threshold=$(config.pedagogical_threshold), learning_rate=$(config.pedagogical_learning_rate)")
    
    if config isa DetourTrapConfig
        println("  Graph ratios: entry=$(config.entry_ratio), continue=$(config.continue_ratio), shortcut=$(config.shortcut_ratio)")
    end
    
    println("\nNuisance/Computational Parameters (can be marginalized or fixed):")
    println("  Statistical: n_seeds=$(config.n_seeds) (marginalize over)")
    println("  Computational: n_samples=$(config.n_samples), max_steps=$(config.max_steps)")
    if config isa DetourTrapConfig
        println("  Scaling: stuck_penalty=$(round(config.stuck_penalty, digits=1)) (normalized)")
    else
        println("  Scaling: stuck_penalty not needed (all paths reachable)")
    end
    println("  Initialization: initial_state=$(config.initial_state)")
    println("  Normalization: backbone_cost=$(config.backbone_cost) (fixed to 1.0)")
    
    println("\nSee PARAMETERS.md for detailed classification and recommendations.")
end

"""
    with_config(base::AbstractSimulationConfig; kwargs...) -> AbstractSimulationConfig

Create a new config by copying base and overriding specified fields.
"""
function with_config(base::AbstractSimulationConfig; kwargs...)
    # Determine which type to create based on base type
    if base isa DetourTrapConfig
        fields = Dict(
            :n_gen => base.n_gen,
            :cost_per_node => base.cost_per_node,
            :selection_temperature => base.selection_temperature,
            :mutation_rate => base.mutation_rate,
            :pedagogical_threshold => base.pedagogical_threshold,
            :pedagogical_learning_rate => base.pedagogical_learning_rate,
            :selection_level => base.selection_level,
            :n_seeds => base.n_seeds,
            :n_samples => base.n_samples,
            :max_steps => base.max_steps,
            :stuck_penalty => base.stuck_penalty,
            :initial_state => base.initial_state,
            :backbone_cost => base.backbone_cost,
            :entry_ratio => base.entry_ratio,
            :continue_ratio => base.continue_ratio,
            :shortcut_ratio => base.shortcut_ratio,
            :planners => base.planners,
        )
        
        # Override with kwargs
        for (key, val) in kwargs
            fields[key] = val
        end
        
        return DetourTrapConfig(; fields...)
    else  # SimplifiedGraphConfig
        fields = Dict(
            :n_gen => base.n_gen,
            :cost_per_node => base.cost_per_node,
            :selection_temperature => base.selection_temperature,
            :mutation_rate => base.mutation_rate,
            :pedagogical_threshold => base.pedagogical_threshold,
            :pedagogical_learning_rate => base.pedagogical_learning_rate,
            :selection_level => base.selection_level,
            :n_seeds => base.n_seeds,
            :n_samples => base.n_samples,
            :max_steps => base.max_steps,
            :initial_state => base.initial_state,
            :backbone_cost => base.backbone_cost,
            :planners => base.planners,
        )
        
        # Override with kwargs
        for (key, val) in kwargs
            fields[key] = val
        end
        
        return SimplifiedGraphConfig(; fields...)
    end
end

# Default configuration instance (backward compatible)
const DEFAULT_CONFIG = DetourTrapConfig()

export AbstractSimulationConfig, DetourTrapConfig, SimplifiedGraphConfig
export print_parameter_summary, with_config, DEFAULT_CONFIG

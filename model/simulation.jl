"""
Cultural Evolution of Task Construals
=====================================

Compares selection-based vs pedagogical cultural transmission
of task construals across different planning algorithms.

Usage: julia -t 10 simulation.jl
"""

using Random
using Graphs
using Statistics
using DelimitedFiles
using RCall
using Base.Threads
using ProgressMeter

# Load modules (order matters for dependencies)
include("config.jl")         # Configuration structures
include("graph_utils.jl")    # Graph utilities + generators
include("planners.jl")       # Planning algorithms
include("inference.jl")      # Approximation methods
include("transmission.jl")   # Cultural transmission models
include("plot_utils.jl")     # Plotting utilities (R-based)

# ============================================================================
# MAIN SIMULATION
# ============================================================================

function run_simulation(; config::SimulationConfig=DEFAULT_CONFIG, verbose=true)
    Random.seed!(42)
    
    if verbose
        println("Julia threads: $(nthreads())")
        if nthreads() == 1
            println("WARNING: Only 1 thread available!")
            println("  Start Julia with: julia -t 10 simulation.jl")
            println("  Or set: export JULIA_NUM_THREADS=10")
        end
    end
    
    # Setup graph and tasks
    g, edges_vec, costs, backbone_mask, shortcut_mask, entry_mask, continuation_mask = create_detour_trap_graph(
        backbone_cost=config.backbone_cost,
        entry_ratio=config.entry_ratio,
        continue_ratio=config.continue_ratio,
        shortcut_ratio=config.shortcut_ratio
    )
    tasks = create_backbone_tasks()
    task_probs = ones(length(tasks)) / length(tasks)
    
    if verbose
        println("=" ^ 70)
        println("CULTURAL EVOLUTION OF TASK CONSTRUALS")
        println("=" ^ 70)
        n_entry = count(entry_mask)
        n_continuation = count(continuation_mask)
        println("\nGraph: $(nv(g)) nodes, $(length(edges_vec)) edges")
        println("  - $(count(backbone_mask)) backbone, $(count(shortcut_mask)) shortcut, $(n_entry) entry, $(n_continuation) continuation")
        println("Tasks: $(length(tasks)) point-to-point journeys")
    end
    
    # Setup models
    inference = MeanFieldApprox(n_samples=config.n_samples)
    selection_model = SelectionModel(scale=config.selection_scale, 
                                      mutation_rate=config.mutation_rate,
                                      mutation_type=config.mutation_type)
    pedagogical_model = PedagogicalModel(threshold=config.pedagogical_threshold,
                                          learning_rate=config.pedagogical_learning_rate)
    
    # Compute normalized stuck_penalty relative to typical journey cost
    # Typical journey: ~10 backbone edges = 10 * backbone_cost
    typical_cost = 10 * config.backbone_cost
    normalized_stuck_penalty = config.stuck_penalty / typical_cost
    
    if verbose && normalized_stuck_penalty < 10
        println("WARNING: stuck_penalty ($(config.stuck_penalty)) is only $(round(normalized_stuck_penalty, digits=1))× typical cost.")
        println("  Consider increasing to ensure it's >> typical journey costs.")
    end
    
    # Run selection evolution
    if verbose
        println("\n" * "=" ^ 70)
        println("SELECTION MODEL (scale=$(config.selection_scale))")
        println("=" ^ 70)
    end
    
    selection_results = Dict{Symbol, Vector{EvolutionHistory}}()
    for planner in ALL_PLANNERS
        selection_results[planner] = Vector{EvolutionHistory}(undef, config.n_seeds)
    end
    
    planner_seed_pairs = [(planner, seed) for planner in ALL_PLANNERS for seed in 1:config.n_seeds]
    total_tasks = length(planner_seed_pairs)
    
    if verbose
        p = Progress(total_tasks, desc="Selection model: ", color=:green, showspeed=true)
    end
    
    @threads for (planner, seed) in planner_seed_pairs
        Random.seed!(seed * 100)
        _, history = run_evolution(selection_model, inference, g, edges_vec, costs, tasks, task_probs;
                                  planner=planner, budget=config.budget,
                                  n_gen=config.n_gen, backbone_mask=backbone_mask,
                                  shortcut_mask=shortcut_mask, entry_mask=entry_mask,
                                  continuation_mask=continuation_mask,
                                  initial_edge_probs=config.initial_edge_probs,
                                  verbose=false)
        selection_results[planner][seed] = history
        
        if verbose
            next!(p)
        end
    end
    
    if verbose
        finish!(p)
        for planner in ALL_PLANNERS
            println("\n--- $(PLANNER_NAMES[planner]) ---")
            if !isempty(selection_results[planner]) && length(selection_results[planner][1].generations) > 0
                last_gen = selection_results[planner][1].generations[end]
                bb = mean([h.backbone_retention[end] for h in selection_results[planner]])
                sc = mean([h.shortcut_retention[end] for h in selection_results[planner]])
                en = mean([h.entry_retention[end] for h in selection_results[planner]])
                cn = mean([h.continuation_retention[end] for h in selection_results[planner]])
                println("  Gen $last_gen: backbone=$(round(bb*100,digits=1))%, shortcut=$(round(sc*100,digits=1))%, entry=$(round(en*100,digits=1))%, continuation=$(round(cn*100,digits=1))%")
            end
        end
    end
    
    # Run pedagogical evolution
    if verbose
        println("\n" * "=" ^ 70)
        println("PEDAGOGICAL MODEL (τ=$(config.pedagogical_threshold))")
        println("=" ^ 70)
    end
    
    pedagogical_results = Dict{Symbol, Vector{EvolutionHistory}}()
    for planner in ALL_PLANNERS
        pedagogical_results[planner] = Vector{EvolutionHistory}(undef, config.n_seeds)
    end
    
    planner_seed_pairs = [(planner, seed) for planner in ALL_PLANNERS for seed in 1:config.n_seeds]
    total_tasks = length(planner_seed_pairs)
    
    if verbose
        p = Progress(total_tasks, desc="Pedagogical model: ", color=:blue, showspeed=true)
    end
    
    @threads for (planner, seed) in planner_seed_pairs
        Random.seed!(seed * 100)
        _, history = run_evolution(pedagogical_model, inference, g, edges_vec, costs, tasks, task_probs;
                                    planner=planner, budget=config.budget,
                                    n_gen=config.n_gen, backbone_mask=backbone_mask,
                                    shortcut_mask=shortcut_mask, entry_mask=entry_mask,
                                    continuation_mask=continuation_mask,
                                    initial_edge_probs=config.initial_edge_probs,
                                    verbose=false)
        pedagogical_results[planner][seed] = history
        
        if verbose
            next!(p)
        end
    end
    
    if verbose
        finish!(p)
        for planner in ALL_PLANNERS
            println("\n--- $(PLANNER_NAMES[planner]) ---")
            if !isempty(pedagogical_results[planner]) && length(pedagogical_results[planner][1].generations) > 0
                last_gen = pedagogical_results[planner][1].generations[end]
                bb = mean([h.backbone_retention[end] for h in pedagogical_results[planner]])
                sc = mean([h.shortcut_retention[end] for h in pedagogical_results[planner]])
                en = mean([h.entry_retention[end] for h in pedagogical_results[planner]])
                cn = mean([h.continuation_retention[end] for h in pedagogical_results[planner]])
                println("  Gen $last_gen: backbone=$(round(bb*100,digits=1))%, shortcut=$(round(sc*100,digits=1))%, entry=$(round(en*100,digits=1))%, continuation=$(round(cn*100,digits=1))%")
            end
        end
    end
    
    return (selection=selection_results, pedagogical=pedagogical_results, 
            graph=g, edges=edges_vec, costs=costs, backbone_mask=backbone_mask,
            shortcut_mask=shortcut_mask)
end

# ============================================================================
# RESULTS SUMMARY
# ============================================================================

function print_summary(results; config::SimulationConfig=DEFAULT_CONFIG)
    println("\n" * "=" ^ 70)
    println("RESULTS SUMMARY")
    println("=" ^ 70)
    
    println("\nSELECTION (gen $(config.n_gen), scale=$(config.selection_scale)):")
    for planner in ALL_PLANNERS
        bb = mean([h.backbone_retention[end] for h in results.selection[planner]])
        sc = mean([h.shortcut_retention[end] for h in results.selection[planner]])
        en = mean([h.entry_retention[end] for h in results.selection[planner]])
        cn = mean([h.continuation_retention[end] for h in results.selection[planner]])
        println("  $(PLANNER_NAMES[planner]): backbone=$(round(bb*100,digits=1))%, shortcut=$(round(sc*100,digits=1))%, entry=$(round(en*100,digits=1))%, continuation=$(round(cn*100,digits=1))%")
    end
    
    println("\nPEDAGOGICAL (gen $(config.n_gen), τ=$(config.pedagogical_threshold)):")
    for planner in [:greedy_fwd, :bestfirst_fwd]
        bb = mean([h.backbone_retention[end] for h in results.pedagogical[planner]])
        sc = mean([h.shortcut_retention[end] for h in results.pedagogical[planner]])
        en = mean([h.entry_retention[end] for h in results.pedagogical[planner]])
        cn = mean([h.continuation_retention[end] for h in results.pedagogical[planner]])
        println("  $(PLANNER_NAMES[planner]): backbone=$(round(bb*100,digits=1))%, shortcut=$(round(sc*100,digits=1))%, entry=$(round(en*100,digits=1))%, continuation=$(round(cn*100,digits=1))%")
    end
end

# ============================================================================
# DATA EXPORT
# ============================================================================

function collect_plot_data(results; config::SimulationConfig=DEFAULT_CONFIG)
    data = []
    
    for planner in ALL_PLANNERS
        planner_str = string(planner)
        algo = planner == :random ? "random" : (contains(planner_str, "greedy") ? "greedy" : "bestfirst")
        direction = planner == :random ? "none" : (contains(planner_str, "fwd") ? "forward" : "backward")
        
        for gen in 0:config.n_gen
            bb = [h.backbone_retention[gen+1] for h in results.selection[planner]]
            sc = [h.shortcut_retention[gen+1] for h in results.selection[planner]]
            en = [h.entry_retention[gen+1] for h in results.selection[planner]]
            cn = [h.continuation_retention[gen+1] for h in results.selection[planner]]
            push!(data, (gen=gen, model="selection", algo=algo, direction=direction,
                         edge_type="backbone", mean=mean(bb), se=std(bb)/sqrt(config.n_seeds)))
            push!(data, (gen=gen, model="selection", algo=algo, direction=direction,
                         edge_type="shortcut", mean=mean(sc), se=std(sc)/sqrt(config.n_seeds)))
            push!(data, (gen=gen, model="selection", algo=algo, direction=direction,
                         edge_type="entry", mean=mean(en), se=std(en)/sqrt(config.n_seeds)))
            push!(data, (gen=gen, model="selection", algo=algo, direction=direction,
                         edge_type="continuation", mean=mean(cn), se=std(cn)/sqrt(config.n_seeds)))
        end
    end
    
    for planner in [:greedy_fwd, :bestfirst_fwd]
        algo = planner == :greedy_fwd ? "greedy" : "bestfirst"
        for gen in 0:config.n_gen
            bb = [h.backbone_retention[gen+1] for h in results.pedagogical[planner]]
            sc = [h.shortcut_retention[gen+1] for h in results.pedagogical[planner]]
            en = [h.entry_retention[gen+1] for h in results.pedagogical[planner]]
            cn = [h.continuation_retention[gen+1] for h in results.pedagogical[planner]]
            push!(data, (gen=gen, model="pedagogical", algo=algo, direction="forward",
                         edge_type="backbone", mean=mean(bb), se=std(bb)/sqrt(config.n_seeds)))
            push!(data, (gen=gen, model="pedagogical", algo=algo, direction="forward",
                         edge_type="shortcut", mean=mean(sc), se=std(sc)/sqrt(config.n_seeds)))
            push!(data, (gen=gen, model="pedagogical", algo=algo, direction="forward",
                         edge_type="entry", mean=mean(en), se=std(en)/sqrt(config.n_seeds)))
            push!(data, (gen=gen, model="pedagogical", algo=algo, direction="forward",
                         edge_type="continuation", mean=mean(cn), se=std(cn)/sqrt(config.n_seeds)))
        end
    end
    
    return data
end

function save_csv(data, filepath)
    open(filepath, "w") do io
        println(io, "generation,model,algorithm,direction,edge_type,mean,se")
        for d in data
            println(io, "$(d.gen),$(d.model),$(d.algo),$(d.direction),$(d.edge_type),$(d.mean),$(d.se)")
        end
    end
end

"""
    save_edge_probs_csv(results, filepath)

Save edge probabilities from EvolutionHistory objects to CSV.
Format: model, planner, seed, generation, edge_idx, probability
"""
function save_edge_probs_csv(results, filepath)
    open(filepath, "w") do io
        println(io, "model,planner,seed,generation,edge_idx,probability")
        
        for (planner, histories) in results.selection
            planner_str = string(planner)
            for (seed, history) in enumerate(histories)
                for (gen_idx, gen) in enumerate(history.generations)
                    for (edge_idx, prob) in enumerate(history.edge_probs[gen_idx])
                        println(io, "selection,$planner_str,$seed,$gen,$edge_idx,$prob")
                    end
                end
            end
        end
        
        for (planner, histories) in results.pedagogical
            planner_str = string(planner)
            for (seed, history) in enumerate(histories)
                for (gen_idx, gen) in enumerate(history.generations)
                    for (edge_idx, prob) in enumerate(history.edge_probs[gen_idx])
                        println(io, "pedagogical,$planner_str,$seed,$gen,$edge_idx,$prob")
                    end
                end
            end
        end
    end
end

"""
    load_edge_probs_csv(filepath, backbone_mask, shortcut_mask, entry_mask, continuation_mask)

Load edge probabilities from CSV and reconstruct EvolutionHistory objects.
"""
function load_edge_probs_csv(filepath, backbone_mask, shortcut_mask, entry_mask, continuation_mask)
    lines = readlines(filepath)
    data_lines = lines[2:end]
    
    selection_results = Dict{Symbol, Vector{EvolutionHistory}}()
    pedagogical_results = Dict{Symbol, Vector{EvolutionHistory}}()
    
    grouped = Dict{Tuple{String, String, Int}, Vector{Tuple{Int, Int, Float64}}}()
    
    for line in data_lines
        parts = split(line, ',')
        model = parts[1]
        planner_str = parts[2]
        seed = parse(Int, parts[3])
        gen = parse(Int, parts[4])
        edge_idx = parse(Int, parts[5])
        prob = parse(Float64, parts[6])
        
        key = (model, planner_str, seed)
        if !haskey(grouped, key)
            grouped[key] = []
        end
        push!(grouped[key], (gen, edge_idx, prob))
    end
    
    for ((model, planner_str, seed), data) in grouped
        planner = Symbol(planner_str)
        
        gens = sort(unique([d[1] for d in data]))
        n_edges = maximum([d[2] for d in data])
        
        edge_probs = [zeros(n_edges) for _ in 1:length(gens)]
        for (gen_idx, gen) in enumerate(gens)
            for (g, e_idx, prob) in data
                if g == gen
                    edge_probs[gen_idx][e_idx] = prob
                end
            end
        end
        
        history = EvolutionHistory(backbone_mask, shortcut_mask, entry_mask, continuation_mask)
        history.generations = gens
        history.edge_probs = edge_probs
        
        for (gen_idx, gen) in enumerate(gens)
            probs = edge_probs[gen_idx]
            push!(history.backbone_retention, mean(probs[backbone_mask]))
            if any(shortcut_mask)
                push!(history.shortcut_retention, mean(probs[shortcut_mask]))
            else
                push!(history.shortcut_retention, 0.0)
            end
            if any(entry_mask)
                push!(history.entry_retention, mean(probs[entry_mask]))
            else
                push!(history.entry_retention, 0.0)
            end
            if any(continuation_mask)
                push!(history.continuation_retention, mean(probs[continuation_mask]))
            else
                push!(history.continuation_retention, 0.0)
            end
            push!(history.total_edges, sum(probs))
        end
        
        if model == "selection"
            if !haskey(selection_results, planner)
                selection_results[planner] = EvolutionHistory[]
            end
            push!(selection_results[planner], history)
        else
            if !haskey(pedagogical_results, planner)
                pedagogical_results[planner] = EvolutionHistory[]
            end
            push!(pedagogical_results[planner], history)
        end
    end
    
    return (selection=selection_results, pedagogical=pedagogical_results)
end

# ============================================================================
# MAIN ENTRY POINT
# ============================================================================

"""
    main(; config::SimulationConfig=DEFAULT_CONFIG)

Run the full simulation pipeline: execute simulation, print summary, save data, and generate plots.
"""
function main(; config::SimulationConfig=DEFAULT_CONFIG)
    isdir("plots") || mkdir("plots")
    
    results = run_simulation(config=config)
    print_summary(results; config=config)
    
    println("\nSaving data...")
    data = collect_plot_data(results; config=config)
    save_csv(data, "plots/evolution_data.csv")
    println("  → plots/evolution_data.csv")
    
    save_edge_probs_csv(results, "plots/edge_probs.csv")
    println("  → plots/edge_probs.csv")
    
    println("\nGenerating line plots...")
    create_plots(data)
    
    println("\nGenerating graph visualizations...")
    create_graph_plots(config.n_gen)
    
    println("\nGenerating edge trajectory plot...")
    create_edge_trajectory_plot()
    
    println("\nDone!")
end


if abspath(PROGRAM_FILE) == @__FILE__
    main()
end

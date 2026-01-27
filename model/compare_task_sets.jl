"""
Compare results with original task set vs expanded task set (all tasks with >5 edges)
"""

include("simulation.jl")

using Statistics

function compare_task_sets(; n_seeds=5, n_gen=10, verbose=true)
    # Create config with fewer seeds/generations for quick comparison
    config = with_config(DEFAULT_CONFIG, n_seeds=n_seeds, n_gen=n_gen)
    
    println("=" ^ 70)
    println("COMPARING TASK SETS")
    println("=" ^ 70)
    
    # Original task set
    println("\n1. ORIGINAL TASK SET")
    println("-" ^ 70)
    tasks_original = create_backbone_tasks()
    println("Tasks: $(length(tasks_original))")
    println("Sample: $(tasks_original[1:min(5, length(tasks_original))])")
    
    # Expanded task set (all tasks with >5 edges)
    println("\n2. EXPANDED TASK SET (>5 edges)")
    println("-" ^ 70)
    tasks_expanded = create_all_long_tasks(min_edges=5)
    println("Tasks: $(length(tasks_expanded))")
    println("Sample: $(tasks_expanded[1:min(5, length(tasks_expanded))])")
    
    # Run simulations
    println("\n" * "=" ^ 70)
    println("RUNNING SIMULATIONS")
    println("=" ^ 70)
    
    # Modify run_simulation to accept custom tasks
    function run_simulation_with_tasks(tasks; config=config, verbose=verbose)
        Random.seed!(42)
        
        g, edges_vec, costs, backbone_mask, shortcut_mask, entry_mask, continuation_mask = create_detour_trap_graph(
            backbone_cost=config.backbone_cost,
            entry_ratio=config.entry_ratio,
            continue_ratio=config.continue_ratio,
            shortcut_ratio=config.shortcut_ratio
        )
        task_probs = ones(length(tasks)) / length(tasks)
        
        if verbose
            println("\nTasks: $(length(tasks)) point-to-point journeys")
        end
        
        inference = MeanFieldApprox(n_samples=config.n_samples)
        selection_model = SelectionModel(scale=config.selection_scale, 
                                          mutation_rate=config.mutation_rate,
                                          mutation_type=config.mutation_type)
        pedagogical_model = PedagogicalModel(threshold=config.pedagogical_threshold,
                                              learning_rate=config.pedagogical_learning_rate)
        
        # Run selection evolution (just one planner for speed)
        selection_results = Dict{Symbol, Vector{EvolutionHistory}}()
        for planner in [:bestfirst_fwd]
            selection_results[planner] = Vector{EvolutionHistory}(undef, config.n_seeds)
        end
        
        planner_seed_pairs = [(planner, seed) for planner in [:bestfirst_fwd] for seed in 1:config.n_seeds]
        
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
        end
        
        # Run pedagogical evolution
        pedagogical_results = Dict{Symbol, Vector{EvolutionHistory}}()
        for planner in [:bestfirst_fwd]
            pedagogical_results[planner] = Vector{EvolutionHistory}(undef, config.n_seeds)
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
        end
        
        return (selection=selection_results, pedagogical=pedagogical_results)
    end
    
    # Run with original tasks
    println("\nRunning with original task set...")
    results_original = run_simulation_with_tasks(tasks_original, config=config, verbose=false)
    
    # Run with expanded tasks
    println("Running with expanded task set...")
    results_expanded = run_simulation_with_tasks(tasks_expanded, config=config, verbose=false)
    
    # Compare results
    println("\n" * "=" ^ 70)
    println("RESULTS COMPARISON")
    println("=" ^ 70)
    
    planner = :bestfirst_fwd
    
    function print_comparison(name, results_orig, results_exp)
        println("\n$name:")
        println("-" ^ 70)
        
        if !isempty(results_orig[planner]) && !isempty(results_exp[planner])
            last_gen_orig = results_orig[planner][1].generations[end]
            last_gen_exp = results_exp[planner][1].generations[end]
            
            # Original
            bb_orig = mean([h.backbone_retention[end] for h in results_orig[planner]])
            sc_orig = mean([h.shortcut_retention[end] for h in results_orig[planner]])
            en_orig = mean([h.entry_retention[end] for h in results_orig[planner]])
            cn_orig = mean([h.continuation_retention[end] for h in results_orig[planner]])
            
            # Expanded
            bb_exp = mean([h.backbone_retention[end] for h in results_exp[planner]])
            sc_exp = mean([h.shortcut_retention[end] for h in results_exp[planner]])
            en_exp = mean([h.entry_retention[end] for h in results_exp[planner]])
            cn_exp = mean([h.continuation_retention[end] for h in results_exp[planner]])
            
            println("Original (gen $last_gen_orig):")
            println("  Backbone:     $(round(bb_orig*100, digits=1))%")
            println("  Shortcut:     $(round(sc_orig*100, digits=1))%")
            println("  Entry:        $(round(en_orig*100, digits=1))%")
            println("  Continuation: $(round(cn_orig*100, digits=1))%")
            
            println("\nExpanded (gen $last_gen_exp):")
            println("  Backbone:     $(round(bb_exp*100, digits=1))%")
            println("  Shortcut:     $(round(sc_exp*100, digits=1))%")
            println("  Entry:        $(round(en_exp*100, digits=1))%")
            println("  Continuation: $(round(cn_exp*100, digits=1))%")
            
            println("\nDifference:")
            println("  Backbone:     $(round((bb_exp - bb_orig)*100, digits=1))%")
            println("  Shortcut:     $(round((sc_exp - sc_orig)*100, digits=1))%")
            println("  Entry:        $(round((en_exp - en_orig)*100, digits=1))%")
            println("  Continuation: $(round((cn_exp - cn_orig)*100, digits=1))%")
        end
    end
    
    print_comparison("SELECTION MODEL", results_original.selection, results_expanded.selection)
    print_comparison("PEDAGOGICAL MODEL", results_original.pedagogical, results_expanded.pedagogical)
    
    return (original=results_original, expanded=results_expanded)
end

if abspath(PROGRAM_FILE) == @__FILE__
    compare_task_sets(n_seeds=5, n_gen=10)
end

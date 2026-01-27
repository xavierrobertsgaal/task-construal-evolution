"""
Parameter Sensitivity Testing
=============================

Run sensitivity analyses to identify which parameters can be marginalized or fixed.

Tests:
1. n_samples sensitivity (20, 30, 50, 100)
2. max_steps usage (check if limit is hit)
3. initial_edge_probs robustness (0.3, 0.5, 0.7)
4. mutation_type comparison (:bitflip vs :drift)
"""

using Random
using Statistics
using DelimitedFiles

include("simulation.jl")

# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

"""
    run_quick_test(config::SimulationConfig; n_gen=5, n_seeds=5, verbose=false)

Run a quick evolution test with reduced generations and seeds for sensitivity testing.
"""
function run_quick_test(config::SimulationConfig; n_gen=5, n_seeds=5, verbose=false)
    Random.seed!(42)
    
    # Setup graph and tasks
    g, edges_vec, costs, backbone_mask, shortcut_mask, entry_mask, continuation_mask = create_detour_trap_graph(
        backbone_cost=config.backbone_cost,
        entry_ratio=config.entry_ratio,
        continue_ratio=config.continue_ratio,
        shortcut_ratio=config.shortcut_ratio
    )
    tasks = create_backbone_tasks()
    task_probs = ones(length(tasks)) / length(tasks)
    
    # Setup models
    inference = MeanFieldApprox(n_samples=config.n_samples)
    selection_model = SelectionModel(scale=config.selection_scale, 
                                      mutation_rate=config.mutation_rate,
                                      mutation_type=config.mutation_type)
    
    # Run a single evolution to get metrics
    Random.seed!(1)
    _, history = run_evolution(selection_model, inference, g, edges_vec, costs, tasks, task_probs;
                              planner=:bestfirst_fwd, budget=config.budget,
                              n_gen=n_gen, backbone_mask=backbone_mask,
                              shortcut_mask=shortcut_mask, entry_mask=entry_mask,
                              continuation_mask=continuation_mask,
                              initial_edge_probs=config.initial_edge_probs,
                              verbose=false)
    
    # Extract final metrics
    if length(history.generations) > 0
        final_gen = history.generations[end]
        bb = history.backbone_retention[end]
        sc = history.shortcut_retention[end]
        en = history.entry_retention[end]
        cn = history.continuation_retention[end]
        return (backbone=bb, shortcut=sc, entry=en, continuation=cn, generation=final_gen)
    else
        return (backbone=0.0, shortcut=0.0, entry=0.0, continuation=0.0, generation=0)
    end
end

"""
    test_n_samples_sensitivity(base_config; n_gen=10, n_seeds=3)

Test sensitivity to n_samples parameter.
"""
function test_n_samples_sensitivity(base_config; n_gen=10, n_seeds=3)
    println("\n" * "=" ^ 70)
    println("TEST 1: n_samples Sensitivity")
    println("=" ^ 70)
    
    n_samples_values = [20, 30, 50, 100]
    results = Dict{Int, Vector{Float64}}()
    
    for n_samples in n_samples_values
        println("\nTesting n_samples = $n_samples...")
        config = with_config(base_config; n_samples=n_samples)
        
        backbone_vals = Float64[]
        shortcut_vals = Float64[]
        entry_vals = Float64[]
        continuation_vals = Float64[]
        
        for seed in 1:n_seeds
            Random.seed!(seed * 100)
            metrics = run_quick_test(config; n_gen=n_gen, n_seeds=1, verbose=false)
            push!(backbone_vals, metrics.backbone)
            push!(shortcut_vals, metrics.shortcut)
            push!(entry_vals, metrics.entry)
            push!(continuation_vals, metrics.continuation)
        end
        
        results[n_samples] = [mean(backbone_vals), mean(shortcut_vals), mean(entry_vals), mean(continuation_vals),
                              std(backbone_vals), std(shortcut_vals), std(entry_vals), std(continuation_vals)]
        
        println("  Backbone:     $(round(mean(backbone_vals)*100, digits=1))% ± $(round(std(backbone_vals)*100, digits=1))%")
        println("  Shortcut:     $(round(mean(shortcut_vals)*100, digits=1))% ± $(round(std(shortcut_vals)*100, digits=1))%")
        println("  Entry:        $(round(mean(entry_vals)*100, digits=1))% ± $(round(std(entry_vals)*100, digits=1))%")
        println("  Continuation: $(round(mean(continuation_vals)*100, digits=1))% ± $(round(std(continuation_vals)*100, digits=1))%")
    end
    
    # Analyze robustness
    println("\n" * "-" ^ 70)
    println("Robustness Analysis:")
    
    backbone_means = [results[n][1] for n in n_samples_values]
    shortcut_means = [results[n][2] for n in n_samples_values]
    trap_means = [results[n][3] for n in n_samples_values]
    
    for (metric_name, means) in [("Backbone", backbone_means), ("Shortcut", shortcut_means), ("Trap", trap_means)]
        cv = std(means) / (mean(means) + 1e-6)  # Add small epsilon to avoid division by zero
        is_robust = cv < 0.1
        println("  $metric_name: CV=$(round(cv*100, digits=1))% $(is_robust ? "✓ ROBUST" : "✗ SENSITIVE")")
    end
    
    # Recommendation
    println("\nRecommendation:")
    if std(backbone_means) < 0.05 && std(shortcut_means) < 0.05 && std(trap_means) < 0.05
        min_stable = minimum(n_samples_values)
        println("  Results are stable across all tested values.")
        println("  → Can fix n_samples to $min_stable (minimum tested)")
    else
        println("  Results vary with n_samples.")
        println("  → Keep as free parameter or use minimum value that gives stable results")
    end
    
    return results
end

"""
    test_max_steps_usage(base_config; n_gen=5)

Test if max_steps limit is ever hit during journeys.
"""
function test_max_steps_usage(base_config; n_gen=5)
    println("\n" * "=" ^ 70)
    println("TEST 2: max_steps Usage Analysis")
    println("=" ^ 70)
    
    # We need to modify execute_journey to track if max_steps was hit
    # For now, we'll use a proxy: check journey costs
    # If stuck_penalty is applied, the cost will be very high
    
    println("\nAnalyzing journey costs to detect if max_steps limit is hit...")
    println("(Journeys that hit max_steps will have very high costs due to stuck_penalty)")
    
    config = with_config(base_config; max_steps=30)
    Random.seed!(42)
    
    g, edges_vec, costs, backbone_mask, shortcut_mask, entry_mask, continuation_mask = create_detour_trap_graph(
        backbone_cost=config.backbone_cost,
        entry_ratio=config.entry_ratio,
        continue_ratio=config.continue_ratio,
        shortcut_ratio=config.shortcut_ratio
    )
    tasks = create_backbone_tasks()
    task_probs = ones(length(tasks)) / length(tasks)
    
    # Sample some construals and check journey costs
    n_edge = length(edges_vec)
    high_costs = 0
    total_journeys = 0
    
    for _ in 1:100
        construal = BitVector(rand(n_edge) .< 0.5)
        cg = subgraph(construal, nv(g), edges_vec)
        
        for (start, goal) in tasks
            cost = execute_journey(cg, g, start, goal, costs, :bestfirst_fwd, config.budget;
                                   max_steps=config.max_steps, stuck_penalty=config.stuck_penalty)
            total_journeys += 1
            if cost >= config.stuck_penalty * 0.9  # Close to stuck_penalty means likely hit limit
                high_costs += 1
            end
        end
    end
    
    hit_rate = high_costs / total_journeys
    
    println("\nResults:")
    println("  Total journeys tested: $total_journeys")
    println("  Journeys with high cost (likely hit max_steps): $high_costs ($(round(hit_rate*100, digits=1))%)")
    
    println("\nRecommendation:")
    if hit_rate < 0.01  # Less than 1%
        println("  max_steps limit is rarely hit (< 1% of journeys)")
        println("  → Can fix max_steps to 100+ or Inf")
    elseif hit_rate < 0.05  # Less than 5%
        println("  max_steps limit is occasionally hit ($(round(hit_rate*100, digits=1))% of journeys)")
        println("  → Consider increasing max_steps to 50-100")
    else
        println("  max_steps limit is frequently hit ($(round(hit_rate*100, digits=1))% of journeys)")
        println("  → Keep max_steps as free parameter or increase significantly")
    end
    
    return (hit_rate=hit_rate, total_journeys=total_journeys, high_costs=high_costs)
end

"""
    test_initial_edge_probs_robustness(base_config; n_gen=10, n_seeds=3)

Test robustness to initial edge probabilities.
"""
function test_initial_edge_probs_robustness(base_config; n_gen=10, n_seeds=3)
    println("\n" * "=" ^ 70)
    println("TEST 3: initial_edge_probs Robustness")
    println("=" ^ 70)
    
    initial_probs = [0.3, 0.5, 0.7]
    results = Dict{Float64, Vector{Float64}}()
    
    for init_prob in initial_probs
        println("\nTesting initial_edge_probs = $init_prob...")
        config = with_config(base_config; initial_edge_probs=init_prob)
        
        backbone_vals = Float64[]
        shortcut_vals = Float64[]
        entry_vals = Float64[]
        continuation_vals = Float64[]
        
        for seed in 1:n_seeds
            Random.seed!(seed * 100)
            metrics = run_quick_test(config; n_gen=n_gen, n_seeds=1, verbose=false)
            push!(backbone_vals, metrics.backbone)
            push!(shortcut_vals, metrics.shortcut)
            push!(entry_vals, metrics.entry)
            push!(continuation_vals, metrics.continuation)
        end
        
        results[init_prob] = [mean(backbone_vals), mean(shortcut_vals), mean(entry_vals), mean(continuation_vals),
                              std(backbone_vals), std(shortcut_vals), std(entry_vals), std(continuation_vals)]
        
        println("  Backbone:     $(round(mean(backbone_vals)*100, digits=1))% ± $(round(std(backbone_vals)*100, digits=1))%")
        println("  Shortcut:     $(round(mean(shortcut_vals)*100, digits=1))% ± $(round(std(shortcut_vals)*100, digits=1))%")
        println("  Entry:        $(round(mean(entry_vals)*100, digits=1))% ± $(round(std(entry_vals)*100, digits=1))%")
        println("  Continuation: $(round(mean(continuation_vals)*100, digits=1))% ± $(round(std(continuation_vals)*100, digits=1))%")
    end
    
    # Analyze convergence robustness
    println("\n" * "-" ^ 70)
    println("Convergence Robustness Analysis:")
    
    backbone_means = [results[p][1] for p in initial_probs]
    shortcut_means = [results[p][2] for p in initial_probs]
    trap_means = [results[p][3] for p in initial_probs]
    
    for (metric_name, means) in [("Backbone", backbone_means), ("Shortcut", shortcut_means), ("Trap", trap_means)]
        cv = std(means) / (mean(means) + 1e-6)
        is_robust = cv < 0.1
        println("  $metric_name: CV=$(round(cv*100, digits=1))% $(is_robust ? "✓ ROBUST" : "✗ SENSITIVE")")
    end
    
    println("\nRecommendation:")
    if std(backbone_means) < 0.05 && std(shortcut_means) < 0.05 && std(trap_means) < 0.05
        println("  Convergence is robust to initialization (CV < 10% for all metrics)")
        println("  → Can marginalize over initial_edge_probs in range [0.3, 0.7]")
    else
        println("  Convergence depends on initialization")
        println("  → Keep initial_edge_probs as free parameter or fix to 0.5")
    end
    
    return results
end

"""
    test_mutation_type_comparison(base_config; n_gen=10, n_seeds=3)

Compare :bitflip vs :drift mutation types.
"""
function test_mutation_type_comparison(base_config; n_gen=10, n_seeds=3)
    println("\n" * "=" ^ 70)
    println("TEST 4: mutation_type Comparison (:bitflip vs :drift)")
    println("=" ^ 70)
    
    mutation_types = [:bitflip, :drift]
    results = Dict{Symbol, Vector{Float64}}()
    
    for mut_type in mutation_types
        println("\nTesting mutation_type = :$mut_type...")
        config = with_config(base_config; mutation_type=mut_type)
        
        backbone_vals = Float64[]
        shortcut_vals = Float64[]
        entry_vals = Float64[]
        continuation_vals = Float64[]
        
        for seed in 1:n_seeds
            Random.seed!(seed * 100)
            metrics = run_quick_test(config; n_gen=n_gen, n_seeds=1, verbose=false)
            push!(backbone_vals, metrics.backbone)
            push!(shortcut_vals, metrics.shortcut)
            push!(entry_vals, metrics.entry)
            push!(continuation_vals, metrics.continuation)
        end
        
        results[mut_type] = [mean(backbone_vals), mean(shortcut_vals), mean(entry_vals), mean(continuation_vals),
                            std(backbone_vals), std(shortcut_vals), std(entry_vals), std(continuation_vals)]
        
        println("  Backbone:     $(round(mean(backbone_vals)*100, digits=1))% ± $(round(std(backbone_vals)*100, digits=1))%")
        println("  Shortcut:     $(round(mean(shortcut_vals)*100, digits=1))% ± $(round(std(shortcut_vals)*100, digits=1))%")
        println("  Entry:        $(round(mean(entry_vals)*100, digits=1))% ± $(round(std(entry_vals)*100, digits=1))%")
        println("  Continuation: $(round(mean(continuation_vals)*100, digits=1))% ± $(round(std(continuation_vals)*100, digits=1))%")
    end
    
    # Compare results
    println("\n" * "-" ^ 70)
    println("Comparison:")
    
    bitflip = results[:bitflip]
    drift = results[:drift]
    
    for (i, metric_name) in enumerate(["Backbone", "Shortcut", "Trap"])
        diff = abs(bitflip[i] - drift[i])
        rel_diff = diff / (mean([bitflip[i], drift[i]]) + 1e-6) * 100
        similar = rel_diff < 10
        println("  $metric_name: difference=$(round(rel_diff, digits=1))% $(similar ? "✓ SIMILAR" : "✗ DIFFERENT")")
    end
    
    println("\nRecommendation:")
    avg_diff = mean([abs(bitflip[i] - drift[i]) / (mean([bitflip[i], drift[i]]) + 1e-6) for i in 1:3]) * 100
    if avg_diff < 10
        println("  Both mutation types give similar results (avg difference < 10%)")
        println("  → Can marginalize over mutation types or fix to :bitflip")
    else
        println("  Mutation types give different results (avg difference = $(round(avg_diff, digits=1))%)")
        println("  → Keep mutation_type as free parameter")
    end
    
    return results
end

# ============================================================================
# MAIN TEST RUNNER
# ============================================================================

function run_all_sensitivity_tests(; quick=false)
    println("=" ^ 70)
    println("PARAMETER SENSITIVITY TESTING")
    println("=" ^ 70)
    println("\nThis will test which parameters can be marginalized or fixed.")
    
    if quick
        println("\nRunning QUICK tests (reduced generations/seeds)...")
        n_gen = 5
        n_seeds = 3
    else
        println("\nRunning FULL tests...")
        n_gen = 10
        n_seeds = 5
    end
    
    # Use simplified config as base
    base_config = create_simplified_config()
    
    # Run all tests
    results = Dict()
    
    println("\n" * "=" ^ 70)
    results[:n_samples] = test_n_samples_sensitivity(base_config; n_gen=n_gen, n_seeds=n_seeds)
    
    results[:max_steps] = test_max_steps_usage(base_config; n_gen=n_gen)
    
    results[:initial_probs] = test_initial_edge_probs_robustness(base_config; n_gen=n_gen, n_seeds=n_seeds)
    
    results[:mutation_type] = test_mutation_type_comparison(base_config; n_gen=n_gen, n_seeds=n_seeds)
    
    println("\n" * "=" ^ 70)
    println("SUMMARY")
    println("=" ^ 70)
    println("\nAll sensitivity tests completed!")
    println("See individual test outputs above for recommendations.")
    println("\nNext steps:")
    println("  1. Review recommendations for each parameter")
    println("  2. Update CONFIG with fixed/marginalized values")
    println("  3. Update PARAMETERS.md with test results")
    
    return results
end

if abspath(PROGRAM_FILE) == @__FILE__
    # Run quick tests by default (use --full for comprehensive tests)
    quick = !("--full" in ARGS)
    run_all_sensitivity_tests(quick=quick)
end

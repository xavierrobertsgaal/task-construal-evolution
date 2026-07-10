"""
Analyze Shortcut Utility vs Cost Per Node Expanded
==================================================

Shows how the utility of including the shortcut (1 -> 5 -> 6 -> 7) vs. not
changes as a function of the cost per node expanded and the number of goal nodes.

The shortcut path: 1 -> 5 -> 6 -> 7 (3 edges)
The main path: 1 -> 2 -> 3 -> 4 -> 7/8/9/... (4+ edges to goal nodes)

As cost_per_node increases, the shortcut becomes more valuable because:
- It requires fewer node expansions to find
- The main path requires exploring more nodes

As n_goal_nodes increases, more terminal nodes connect to station 4 (the hub).
"""

using Graphs
using Printf
using RCall
using Random

include("graph_utils.jl")
include("planners.jl")

"""
Trace how Dijkstra's algorithm plans from start to goal.
Returns the order of node expansions and the final path.
Shuffles neighbors to avoid node index bias.
"""
function trace_dijkstra(construal_graph, start, goal, edge_costs)
    queue = [(0.0, start, [start])]
    dist = Dict(start => 0.0)
    visited = Set{Int}()
    expansion_order = Int[]
    
    while !isempty(queue)
        sort!(queue, by=x->x[1])
        current_cost, current, path = popfirst!(queue)
        
        current in visited && continue
        push!(visited, current)
        push!(expansion_order, current)
        
        current == goal && return (path, expansion_order)
        
        # Shuffle neighbors to avoid node index bias when costs are equal
        neighbors_list = collect(outneighbors(construal_graph, current))
        shuffle!(neighbors_list)
        
        for neighbor in neighbors_list
            neighbor in visited && continue
            edge_cost = edge_costs[Edge(current, neighbor)]
            new_cost = current_cost + edge_cost
            if !haskey(dist, neighbor) || new_cost < dist[neighbor]
                dist[neighbor] = new_cost
                push!(queue, (new_cost, neighbor, vcat(path, neighbor)))
            end
        end
    end
    return (Int[], expansion_order)
end

"""
Compute analytical predictions for Dijkstra's search cost.

Path length (edge traversals):
- Shortcut to goal 7: 3 edges (1->5->6->7)
- Main path to any goal: 4 edges (1->2->3->4->goal)

Node expansions (not counting start node 1):
- Without shortcut: 3 + (n_goals + 1)/2
  - Expand 2, 3, 4 (3 nodes), then search among n_goals goals
  
- With shortcut, goal = 7: 5.5
  - Expand {2,5} (2) + {3,6} (2) + search among {4,7} ((2+1)/2 = 1.5)
  
- With shortcut, goal ≠ 7: 6 + n_goals/2
  - Expand {2,5} (2) + {3,6} (2) + {4,7} (2) + search among (n_goals-1) goals
"""
function analytical_cost(n_goals::Int, cost_per_node::Float64, edge_cost::Float64, with_shortcut::Bool)
    if with_shortcut
        # Case 1: goal is 7 (prob = 1/n_goals)
        path_length_7 = 3.0
        expansions_7 = 2 + 2 + 1.5  # {2,5} + {3,6} + avg position of 7 in {4,7}
        cost_if_goal_7 = path_length_7 * edge_cost + expansions_7 * cost_per_node
        
        # Case 2: goal is not 7 (prob = 1 - 1/n_goals)
        path_length_not_7 = 4.0
        # Expand {2,5} + {3,6} + {4,7} + search among (n_goals-1) goals
        expansions_not_7 = 2 + 2 + 2 + (n_goals - 1 + 1) / 2  # = 6 + n_goals/2
        cost_if_not_7 = path_length_not_7 * edge_cost + expansions_not_7 * cost_per_node
        
        # Weighted average
        prob_goal_7 = 1.0 / n_goals
        return prob_goal_7 * cost_if_goal_7 + (1 - prob_goal_7) * cost_if_not_7
    else
        # Without shortcut: path_length = 4 (1->2->3->4->goal)
        path_length = 4.0
        # Expand 2, 3, 4, then search among n_goals goals
        expansions = 3 + (n_goals + 1) / 2
        return path_length * edge_cost + expansions * cost_per_node
    end
end

function analyze_shortcut_utility(; cost_per_node_range = 0.0:0.01:1.0, edge_cost = 1.0, n_goal_nodes_range = 3:3, n_samples = 100)
    all_results = []
    
    for n_goal_nodes in n_goal_nodes_range
        # Create the simplified graph with n_goal_nodes
        g, edges_vec, costs, main_path_mask, shortcut_mask = create_simplified_graph(edge_cost=edge_cost, n_goal_nodes=n_goal_nodes)
        tasks = create_simplified_tasks(n_goal_nodes=n_goal_nodes)
        task_probs = ones(length(tasks)) / length(tasks)
        
        # Find shortcut edges: (1,5), (5,6), (6,7)
        shortcut_edge_indices = findall(shortcut_mask)
        
        # Find main path edges: (1,2), (2,3), (3,4), and all (4, goal) edges
        main_path_mask = BitVector([(src(e) == 1 && dst(e) == 2) || 
                                    (src(e) == 2 && dst(e) == 3) || 
                                    (src(e) == 3 && dst(e) == 4) ||
                                    (src(e) == 4) for e in edges_vec])
        
        if n_goal_nodes == first(n_goal_nodes_range)
            println("Shortcut edges: ", [edges_vec[i] for i in shortcut_edge_indices])
            println("Main path edges: ", [edges_vec[i] for i in findall(main_path_mask)])
        end
        
        # Create construal WITH shortcut (main path + shortcut)
        construal_with_shortcut = copy(main_path_mask)
        for i in shortcut_edge_indices
            construal_with_shortcut[i] = true
        end
        
        # Create construal WITHOUT shortcut (main path only, no shortcut)
        construal_without_shortcut = copy(main_path_mask)
        
        # Trace Dijkstra's planning for first task (1, 7) and (1, 8) if available
        if n_goal_nodes == first(n_goal_nodes_range)
            println("\n" * "=" ^ 80)
            println("DIJKSTRA PLANNING TRACE")
            println("=" ^ 80)
            
            for task_idx in 1:min(2, length(tasks))
                start, goal = tasks[task_idx]
                println("\nTask: $start -> $goal")
                
                # With shortcut
                construal_graph_with = subgraph(construal_with_shortcut, nv(g), edges_vec)
                path_with, expansions_with = trace_dijkstra(construal_graph_with, start, goal, costs)
                println("  WITH shortcut:")
                println("    Expansions: ", expansions_with)
                println("    Path: ", path_with)
                
                # Without shortcut
                construal_graph_without = subgraph(construal_without_shortcut, nv(g), edges_vec)
                path_without, expansions_without = trace_dijkstra(construal_graph_without, start, goal, costs)
                println("  WITHOUT shortcut:")
                println("    Expansions: ", expansions_without)
                println("    Path: ", path_without)
                println("    Extra expansions: ", length(expansions_without) - length(expansions_with))
            end
        end
        
        # Compute utility for each cost_per_node value
        for cost_per_node in cost_per_node_range
            # Compute average journey cost WITH shortcut (multiple samples to average over shuffling)
            total_cost_with = 0.0
            task_costs_with = Dict()
            for sample in 1:n_samples
                for (task, prob) in zip(tasks, task_probs)
                    start, goal = task
                    cost = execute_journey_single_plan(
                        subgraph(construal_with_shortcut, nv(g), edges_vec),
                        start, goal, costs, cost_per_node
                    )
                    if sample == 1
                        task_costs_with[task] = cost
                    else
                        task_costs_with[task] = (task_costs_with[task] * (sample - 1) + cost) / sample
                    end
                end
            end
            total_cost_with = sum([task_costs_with[task] * prob for (task, prob) in zip(tasks, task_probs)])
            
            # Compute average journey cost WITHOUT shortcut (multiple samples)
            total_cost_without = 0.0
            task_costs_without = Dict()
            for sample in 1:n_samples
                for (task, prob) in zip(tasks, task_probs)
                    start, goal = task
                    cost = execute_journey_single_plan(
                        subgraph(construal_without_shortcut, nv(g), edges_vec),
                        start, goal, costs, cost_per_node
                    )
                    if sample == 1
                        task_costs_without[task] = cost
                    else
                        task_costs_without[task] = (task_costs_without[task] * (sample - 1) + cost) / sample
                    end
                end
            end
            total_cost_without = sum([task_costs_without[task] * prob for (task, prob) in zip(tasks, task_probs)])
            
            # Analytical predictions
            analytical_with = analytical_cost(n_goal_nodes, cost_per_node, edge_cost, true)
            analytical_without = analytical_cost(n_goal_nodes, cost_per_node, edge_cost, false)
            
            # Debug: print per-task costs and analytical comparison for a sample cost_per_node
            if cost_per_node == first(cost_per_node_range) && n_goal_nodes == first(n_goal_nodes_range)
                println("\n" * "=" ^ 80)
                println("PER-TASK COSTS (cost_per_node = $cost_per_node, averaged over $n_samples samples)")
                println("=" ^ 80)
                for task in tasks
                    println("  Task $task: with=$(task_costs_with[task]), without=$(task_costs_without[task]), diff=$(task_costs_without[task] - task_costs_with[task])")
                end
                println("\nAnalytical predictions:")
                println("  With shortcut: $analytical_with (sampling: $total_cost_with, diff: $(abs(analytical_with - total_cost_with)))")
                println("  Without shortcut: $analytical_without (sampling: $total_cost_without, diff: $(abs(analytical_without - total_cost_without)))")
            end
            
            push!(all_results, (n_goal_nodes=n_goal_nodes, cost_per_node=cost_per_node, 
                                cost_with=total_cost_with, cost_without=total_cost_without,
                                analytical_with=analytical_with, analytical_without=analytical_without))
        end
    end
    
    return all_results
end

function print_results(results)
    println("\n" * "=" ^ 80)
    println("SHORTCUT UTILITY ANALYSIS")
    println("=" ^ 80)
    println("\nN Goals | Cost Per Node | Cost (with) | Cost (without)")
    println("-" ^ 80)
    
    # Group by n_goal_nodes
    n_goal_nodes_values = sort(unique([r.n_goal_nodes for r in results]))
    for n_goals in n_goal_nodes_values
        results_subset = [r for r in results if r.n_goal_nodes == n_goals]
        step = max(1, length(results_subset) ÷ 20)  # Print ~20 results per n_goal_nodes
        for r in results_subset[1:step:end]
            println(@sprintf("%7d | %13.3f | %11.3f | %14.3f",
                            r.n_goal_nodes, r.cost_per_node, r.cost_with, r.cost_without))
        end
        if n_goals != last(n_goal_nodes_values)
            println()
        end
    end
end

function plot_results(results; save_path="model/plots/shortcut_utility.png")
    n_goal_nodes = [r.n_goal_nodes for r in results]
    cost_per_node = [r.cost_per_node for r in results]
    cost_with = [r.cost_with for r in results]
    cost_without = [r.cost_without for r in results]
    analytical_with = [r.analytical_with for r in results]
    analytical_without = [r.analytical_without for r in results]
    
    @rput n_goal_nodes cost_per_node cost_with cost_without analytical_with analytical_without save_path
    
    R"""
    library(ggplot2)
    library(dplyr)
    library(tidyr)
    
    df <- data.frame(n_goal_nodes=as.factor(n_goal_nodes), cost_per_node=cost_per_node, 
                     cost_with=cost_with, cost_without=cost_without,
                     analytical_with=analytical_with, analytical_without=analytical_without)
    df <- df |> mutate(
        cost_diff = cost_without - cost_with,
        analytical_diff = analytical_without - analytical_with
    )
    
    # Find the range around breakeven (where cost_diff crosses 0)
    y_range <- range(c(df$cost_diff, df$analytical_diff))
    y_margin <- diff(y_range) * 0.1
    y_limits <- c(y_range[1] - y_margin, y_range[2] + y_margin)
    
    # Reshape for plotting both sampling and analytical
    df_long <- df |> 
        select(n_goal_nodes, cost_per_node, cost_diff, analytical_diff) |>
        pivot_longer(cols=c(cost_diff, analytical_diff), names_to="method", values_to="diff") |>
        mutate(method = ifelse(method == "cost_diff", "Sampling", "Analytical"))
    
    ggplot(df_long, aes(x=cost_per_node, y=diff, color=n_goal_nodes, linetype=method)) + 
        geom_line() + 
        geom_hline(yintercept=0, linetype="dashed", color="gray") +
        coord_cartesian(ylim=y_limits) +
        labs(title="Shortcut Cost Difference vs Cost Per Node Expanded", 
             x="Cost Per Node Expanded", 
             y="Cost Difference (Without - With Shortcut)",
             color="N Goal Nodes",
             linetype="Method") +
        theme_minimal()
    ggsave(save_path, width=7.5, height=4.5)
    """
end


println("Analyzing shortcut utility vs cost per node expanded...")
println("Running with multiple samples to average over Dijkstra shuffling...")
results = analyze_shortcut_utility(n_goal_nodes_range=3:4, n_samples=1000)
print_results(results)
plot_results(results)
println("Done!")

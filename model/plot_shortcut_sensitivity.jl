"""
Plot sensitivity of shortcut edge retention to search cost multiplier.

Creates a line plot showing the proportion of maps including the first shortcut edge
over generations, with separate lines for different cost_per_node values.
"""

using RCall

export plot_shortcut_sensitivity

"""
    plot_shortcut_sensitivity(config_base::SimplifiedGraphConfig, 
                             cost_per_node_values::Union{Vector{Float64}, StepRangeLen{Float64}};
                             n_seeds::Int=10, output_file::String="plots/shortcut_sensitivity.png")

Run simulations with different cost_per_node values and plot shortcut edge retention.

Parameters:
- config_base: Base configuration (cost_per_node will be overridden)
- cost_per_node_values: Vector or range of cost_per_node values to test (e.g., [0.1, 0.3, 0.6, 1.0] or 0.1:0.1:2.0)
- n_seeds: Number of random seeds per cost value
- output_file: Where to save the plot
"""
function plot_shortcut_sensitivity(config_base::SimplifiedGraphConfig,
                                  cost_per_node_values::Union{Vector{Float64}, StepRangeLen{Float64}};
                                  n_seeds::Int=10,
                                  output_file::String="plots/shortcut_sensitivity.png")
    # Note: Assumes simulation.jl and graph_utils.jl are already included
    
    # Convert range to vector if needed
    cost_values = collect(cost_per_node_values)
    
    # Get graph structure to identify first shortcut edge
    g, edges_vec, costs, main_path_mask, shortcut_mask = create_simplified_graph(
        edge_cost=config_base.backbone_cost, n_goal_nodes=3
    )
    shortcut_indices = findall(shortcut_mask)
    first_shortcut_idx = shortcut_indices[1]  # First shortcut edge index
    
    println("First shortcut edge: $(edges_vec[first_shortcut_idx]) (index $first_shortcut_idx)")
    println("Grid searching through $(length(cost_values)) cost_per_node values: $cost_values")
    
    # Collect data: (generation, cost_per_node, proportion)
    all_data = []
    
    for cost_per_node in cost_values
        println("\nRunning with cost_per_node = $cost_per_node...")
        config = with_config(config_base; cost_per_node=cost_per_node, n_seeds=n_seeds)
        
        results = run_simulation(config=config)
        
        # Extract first shortcut edge probability over generations
        for planner in config.planners
            if haskey(results.selection, planner) && !isempty(results.selection[planner])
                # Use first seed as template for generations
                history = results.selection[planner][1]
                n_gen = length(history.generations) - 1
                
                for gen in 0:n_gen
                    gen_idx = gen + 1
                    # Get edge probabilities for this generation (averaged across seeds)
                    first_shortcut_probs = [h.edge_probs[gen_idx][first_shortcut_idx] 
                                            for h in results.selection[planner]]
                    avg_prob = mean(first_shortcut_probs)
                    
                    push!(all_data, (generation=gen, cost_per_node=cost_per_node, 
                                     proportion=avg_prob, planner=string(planner)))
                end
            end
        end
    end
    
    # Prepare data for R
    generations = [d.generation for d in all_data]
    cost_per_nodes = [d.cost_per_node for d in all_data]
    proportions = [d.proportion for d in all_data]
    planners = [d.planner for d in all_data]
    n_cost_values = length(unique(cost_per_nodes))
    
    @rput generations cost_per_nodes proportions planners output_file n_cost_values
    
    R"""
    library(ggplot2)
    library(dplyr)
    
    df <- data.frame(
        generation = $generations,
        cost_per_node = $cost_per_nodes,
        proportion = $proportions,
        planner = $planners
    )
    
    # Use continuous color scale if more than 10 values, otherwise discrete
    if ($n_cost_values > 10) {
        p <- df |>
            ggplot(aes(x = generation, y = proportion, color = cost_per_node, group = cost_per_node)) +
            geom_line(linewidth = 1, alpha = 0.8) +
            geom_point(size = 2, alpha = 0.6) +
            scale_y_continuous(limits = c(0, 1), labels = scales::percent) +
            scale_color_viridis_c(name = "Cost per\nNode", option = "plasma")
    } else {
        p <- df |>
            ggplot(aes(x = generation, y = proportion, color = factor(cost_per_node), group = cost_per_node)) +
            geom_line(linewidth = 1, alpha = 0.8) +
            geom_point(size = 2, alpha = 0.6) +
            scale_y_continuous(limits = c(0, 1), labels = scales::percent) +
            scale_color_viridis_d(name = "Cost per\nNode", option = "plasma")
    }
    
    p <- p +
        labs(
            x = "Generation",
            y = "Proportion of Maps with First Shortcut Edge",
            title = "Shortcut Edge Retention vs Search Cost",
            subtitle = "First shortcut edge (1→5) inclusion probability over generations"
        ) +
        theme_bw(base_size = 12) +
        theme(
            legend.position = "right",
            plot.title = element_text(face = "bold", hjust = 0, family = "serif"),
            plot.subtitle = element_text(hjust = 0, family = "sans"),
            text = element_text(family = "sans")
        )
    
    # Save plot
    dir.create(dirname($output_file), showWarnings = FALSE, recursive = TRUE)
    ggsave($output_file, p, width = 10, height = 6, dpi = 150, bg = "white")
    cat(sprintf("  → %s\n", $output_file))
    
    invisible(NULL)
    """
    
    return nothing
end

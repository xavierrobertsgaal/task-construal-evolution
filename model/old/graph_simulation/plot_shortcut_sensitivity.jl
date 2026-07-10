"""
Plot sensitivity of shortcut edge retention to search cost multiplier.

Creates a line plot showing the proportion of maps including the first shortcut edge
over generations, with separate lines for different cost_per_node values.
"""

using RCall

export plot_shortcut_sensitivity, plot_full_construal_sensitivity
export collect_sensitivity_data

"""
    collect_sensitivity_data(config_base::SimplifiedGraphConfig,
                             cost_per_node_values::Union{Vector{Float64}, StepRangeLen{Float64}};
                             n_seeds::Int=10) -> Vector{NamedTuple}

Run simulations once per cost_per_node and collect both shortcut and full-construal metrics.

Returns a vector of (generation, cost_per_node, planner, first_shortcut_proportion, full_construal_proportion).
full_construal_proportion is nothing when not construal-level evolution.
"""
function collect_sensitivity_data(config_base::SimplifiedGraphConfig,
                                  cost_per_node_values::Union{Vector{Float64}, StepRangeLen{Float64}};
                                  n_seeds::Int=10)
    cost_values = collect(cost_per_node_values)
    
    g, edges_vec, costs, main_path_mask, shortcut_mask = create_simplified_graph(
        edge_cost=config_base.backbone_cost, n_goal_nodes=3
    )
    shortcut_indices = findall(shortcut_mask)
    first_shortcut_idx = shortcut_indices[1]
    
    all_data = []
    
    for cost_per_node in cost_values
        println("Running with cost_per_node = $cost_per_node...")
        config = with_config(config_base; cost_per_node=cost_per_node, n_seeds=n_seeds)
        results = run_simulation(config=config)
        
        for planner in config.planners
            if haskey(results.selection, planner) && !isempty(results.selection[planner])
                histories = results.selection[planner]
                history = histories[1]
                n_gen = length(history.generations) - 1
                has_full = has_construal_level(history)
                
                for gen in 0:n_gen
                    gen_idx = gen + 1
                    first_shortcut_probs = [h.edge_probs[gen_idx][first_shortcut_idx] for h in histories]
                    first_shortcut_proportion = mean(first_shortcut_probs)
                    
                    full_construal_proportion = nothing
                    if has_full
                        full_probs = [full_construal_retention_at(h, gen_idx) for h in histories]
                        valid = [p for p in full_probs if p !== nothing]
                        full_construal_proportion = isempty(valid) ? nothing : mean(valid)
                    end
                    
                    push!(all_data, (generation=gen, cost_per_node=cost_per_node, planner=string(planner),
                                     first_shortcut_proportion=first_shortcut_proportion,
                                     full_construal_proportion=full_construal_proportion))
                end
            end
        end
    end
    
    return all_data
end

"""
    plot_shortcut_sensitivity(data::AbstractVector; output_file::String="plots/shortcut_sensitivity.png")

Plot shortcut edge retention from pre-computed data (from collect_sensitivity_data).
Data may have :first_shortcut_proportion or legacy :proportion.
"""
function plot_shortcut_sensitivity(data::AbstractVector;
                                     output_file::String="plots/shortcut_sensitivity.png")
    proportion_key = haskey(first(data), :first_shortcut_proportion) ? :first_shortcut_proportion : :proportion
    proportions = [d[proportion_key] for d in data]
    generations = [d.generation for d in data]
    cost_per_nodes = [d.cost_per_node for d in data]
    planners = [d.planner for d in data]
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
            scale_y_continuous(limits = c(0, 1), labels = scales::percent) +
            scale_color_viridis_c(name = "Cost per\nVertex", option = "plasma")
    } else {
        p <- df |>
            ggplot(aes(x = generation, y = proportion, color = factor(cost_per_node), group = cost_per_node)) +
            geom_line(linewidth = 1, alpha = 0.8) +
            scale_y_continuous(limits = c(0, 1), labels = scales::percent) +
            scale_color_viridis_d(name = "Cost per\nVertex", option = "plasma")
    }
    
    p <- p +
        scale_x_continuous(breaks = seq(0, max(df$generation), by = 5)) +
        labs(
            x = "Generation",
            y = "Proportion of Construals",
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
    ggsave($output_file, p, width = 7.5, height = 4.5, dpi = 150, bg = "white")
    cat(sprintf("  → %s\n", $output_file))
    
    invisible(NULL)
    """
    
    return nothing
end

"""
    plot_full_construal_sensitivity(data::AbstractVector; output_file::String="plots/full_construal_sensitivity.png")

Plot full construal retention from pre-computed data (from collect_sensitivity_data).
Uses rows where full_construal_proportion is not nothing.
"""
function plot_full_construal_sensitivity(data::AbstractVector;
                                         output_file::String="plots/full_construal_sensitivity.png")
    full_data = [d for d in data if get(d, :full_construal_proportion, nothing) !== nothing]
    isempty(full_data) && error("No full construal retention data; ensure selection_level=:construal and SimplifiedGraphConfig")
    proportions = [d.full_construal_proportion for d in full_data]
    generations = [d.generation for d in full_data]
    cost_per_nodes = [d.cost_per_node for d in full_data]
    planners = [d.planner for d in full_data]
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
    if ($n_cost_values > 10) {
        p <- df |>
            ggplot(aes(x = generation, y = proportion, color = cost_per_node, group = cost_per_node)) +
            geom_line(linewidth = 1, alpha = 0.8) +
            scale_y_continuous(limits = c(0, 1), labels = scales::percent) +
            scale_color_viridis_c(name = "Cost per\nVertex", option = "plasma")
    } else {
        p <- df |>
            ggplot(aes(x = generation, y = proportion, color = factor(cost_per_node), group = cost_per_node)) +
            geom_line(linewidth = 1, alpha = 0.8) +
            scale_y_continuous(limits = c(0, 1), labels = scales::percent) +
            scale_color_viridis_d(name = "Cost per\nVertex", option = "plasma")
    }
    p <- p +
        labs(
            x = "Generation",
            y = "Proportion with Full Construal",
            title = "Full Construal Retention vs Search Cost",
            subtitle = "P(all shortcut edges included) over generations"
        ) +
        theme_bw(base_size = 12) +
        theme(
            legend.position = "right",
            plot.title = element_text(face = "bold", hjust = 0, family = "serif"),
            plot.subtitle = element_text(hjust = 0, family = "sans"),
            text = element_text(family = "sans")
        )
    dir.create(dirname($output_file), showWarnings = FALSE, recursive = TRUE)
    ggsave($output_file, p, width = 7.5, height = 4.5, dpi = 150, bg = "white")
    cat(sprintf("  → %s\n", $output_file))
    invisible(NULL)
    """
    return nothing
end

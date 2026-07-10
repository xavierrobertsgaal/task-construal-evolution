"""
Plotting utilities for cultural evolution simulations.

This module provides all visualization functions using R via RCall:
1. Line plots showing edge retention over generations
2. Graph visualizations showing edge probabilities by generation
"""

using RCall

# Import config types (assumes config.jl is included before this)
# SimplifiedGraphConfig and DetourTrapConfig should be available

export create_plots, create_graph_plots, create_edge_trajectory_plot, plot_simplified_graph, create_simplified_graph_plots

# ============================================================================
# LINE PLOTS (edge retention over generations)
# ============================================================================

"""
    create_plots(data; config::AbstractSimulationConfig)

Generate line plots showing edge retention over generations.
Requires: data from collect_plot_data()
"""
function create_plots(data; config::AbstractSimulationConfig)
    gen = [d.gen for d in data]
    model = [d.model for d in data]
    algo = [d.algo for d in data]
    dir = [d.direction for d in data]
    edge = [d.edge_type for d in data]
    mn = [d.mean for d in data]
    se = [d.se for d in data]
    
    is_simplified = config isa SimplifiedGraphConfig
    
    @rput gen model algo dir edge mn se is_simplified
    
    R"""
    library(ggplot2)
    library(dplyr)
    
    df <- data.frame(generation=$gen, model=$model, algorithm=$algo, 
                     direction=$dir, edge_type=$edge, mean=$mn, se=$se)
    df$planner <- paste(df$algorithm, df$direction, sep="_")
    df$planner[df$algorithm == "random"] <- "random"
    
    if ($is_simplified) {
        # Simplified graph: main_path and shortcut only
        df$edge_type <- factor(df$edge_type, levels=c("main_path", "shortcut"))
        color_vals <- c("main_path"="#2166AC", "shortcut"="#4DAF4A")
    } else {
        # Detour trap graph: all edge types
        df$edge_type <- factor(df$edge_type, levels=c("backbone", "shortcut", "entry", "continuation"))
        color_vals <- c("backbone"="#2166AC", "shortcut"="#4DAF4A", "entry"="#984EA3", "continuation"="#B2182B")
    }
    
    # Selection evolution by planner
    df_selection <- df |> filter(model == "selection")
    if (nrow(df_selection) > 0) {
        n_planners <- length(unique(df_selection$planner))
        ncol_val <- min(3, n_planners)
        
        p1 <- df_selection |>
            ggplot(aes(x=generation, y=mean, color=edge_type, fill=edge_type)) +
            geom_ribbon(aes(ymin=pmax(0, mean-se), ymax=pmin(1, mean+se)), alpha=0.2, color=NA) +
            geom_line(linewidth=0.8) +
            facet_wrap(~planner, ncol=ncol_val) +
            scale_color_manual(values=color_vals) +
            scale_fill_manual(values=color_vals) +
            scale_y_continuous(limits=c(0, 1), labels=scales::percent) +
            labs(x="Generation", y="Edge Retention", title="Selection Model",
                 color="Edge Type", fill="Edge Type") +
            theme_bw(base_size=11) + 
            theme(
                legend.position="bottom",
                plot.title = element_text(face = "bold", hjust = 0, family = "serif"),
                text = element_text(family = "sans")
            )
        ggsave("plots/selection_evolution.png", p1, width=max(6, ncol_val * 2.625), height=4.5, dpi=150)
    }
    
    # Model comparison (forward planners only, if both models exist)
    df_comparison <- df |> 
        filter(algorithm %in% c("greedy", "bestfirst"), direction == "forward")
    
    if (nrow(df_comparison) > 0 && length(unique(df_comparison$model)) > 1) {
        n_algorithms <- length(unique(df_comparison$algorithm))
        ncol_val <- min(2, n_algorithms)
        
        p2 <- df_comparison |>
            mutate(model_label = ifelse(model == "selection", "Selection", "Pedagogical")) |>
            ggplot(aes(x=generation, y=mean, color=edge_type, linetype=model_label)) +
            geom_line(linewidth=0.8) +
            facet_wrap(~algorithm, ncol=ncol_val) +
            scale_color_manual(values=color_vals) +
            scale_y_continuous(limits=c(0, 1), labels=scales::percent) +
            labs(x="Generation", y="Edge Retention", title="Selection vs Pedagogical",
                 color="Edge Type", linetype="Model") +
            theme_bw(base_size=11) + 
            theme(
                legend.position="bottom",
                plot.title = element_text(face = "bold", hjust = 0, family = "serif"),
                text = element_text(family = "sans")
            )
        ggsave("plots/model_comparison.png", p2, width=max(4.5, ncol_val * 3), height=3, dpi=150)
    } else if (nrow(df_comparison) > 0) {
        # Only one model available, skip comparison plot
        cat("Skipping model comparison (only one model available)\n")
    }
    
    cat("Line plots saved to plots/\n")
    invisible(NULL)
    """
    return nothing
end

# ============================================================================
# GRAPH VISUALIZATIONS (edge probabilities on network)
# ============================================================================

"""
    create_graph_plots(n_gen)

Generate graph visualizations showing edge probabilities at start, halfway, and end.
Uses R with igraph for maximum visual distinction.

Reads from: plots/edge_probs.csv
Outputs to: plots/graphs/
"""
function create_graph_plots(n_gen::Int; gens_to_plot::Union{Int, Vector{Int}}=3, output_dir::String="plots/graphs")
    if gens_to_plot isa Int
        n_graphs = gens_to_plot
        if n_graphs <= 1
            gens_to_plot_vec = [0]
        else
            step = n_gen ÷ (n_graphs - 1)
            gens_to_plot_vec = [i * step for i in 0:(n_graphs-1)]
            # Ensure final generation is included
            if gens_to_plot_vec[end] != n_gen
                gens_to_plot_vec[end] = n_gen
            end
        end
    else
        gens_to_plot_vec = gens_to_plot
    end
    
    @rput gens_to_plot_vec output_dir
    
    R"""
    library(tidyverse)
    library(igraph)
    
    CSV_FILE <- "plots/edge_probs.csv"
    OUTPUT_DIR <- $output_dir
    N_NODES <- 29
    
    dir.create(OUTPUT_DIR, showWarnings = FALSE, recursive = TRUE)
    
    cat("Loading edge probability data...\n")
    df <- read_csv(CSV_FILE, col_types = "cciiid", show_col_types = FALSE)
    
    gens_to_plot <- c($gens_to_plot_vec)
    cat(sprintf("Generations to plot: %s\n", paste(gens_to_plot, collapse=", ")))
    
    # Average probabilities across seeds
    df_avg <- df |>
      group_by(model, planner, generation, edge_idx) |>
      summarise(prob = mean(probability), .groups = "drop") |>
      filter(generation %in% gens_to_plot)
    
    # ========================================================================
    # GRAPH STRUCTURE (matches create_detour_trap_graph in Julia)
    # ========================================================================
    
    create_graph_structure <- function() {
      edge_list <- list()
      edge_idx <- 1
      
      # Backbone: 1 → 2 → ... → 10 (bidirectional)
      for (i in 1:9) {
        edge_list[[edge_idx]] <- c(i, i+1, "backbone")
        edge_idx <- edge_idx + 1
        edge_list[[edge_idx]] <- c(i+1, i, "backbone")
        edge_idx <- edge_idx + 1
      }
      
      # Detour traps
      detour_start <- 11
      detour_configs <- list(
        list(backbone_node = 2, detour_length = 4),
        list(backbone_node = 4, detour_length = 5),
        list(backbone_node = 6, detour_length = 4),
        list(backbone_node = 8, detour_length = 5)
      )
      
      for (config in detour_configs) {
        backbone_node <- config$backbone_node
        detour_length <- config$detour_length
        first_detour <- detour_start
        
        # Entry (purple, 0.6 cost)
        edge_list[[edge_idx]] <- c(backbone_node, first_detour, "entry")
        edge_idx <- edge_idx + 1
        edge_list[[edge_idx]] <- c(first_detour, backbone_node, "entry")
        edge_idx <- edge_idx + 1
        
        # Continuation (red, 2.0 cost)
        for (j in 1:(detour_length-1)) {
          edge_list[[edge_idx]] <- c(detour_start + j - 1, detour_start + j, "continuation")
          edge_idx <- edge_idx + 1
          edge_list[[edge_idx]] <- c(detour_start + j, detour_start + j - 1, "continuation")
          edge_idx <- edge_idx + 1
        }
        
        # Reconnect (entry edges)
        reconnect_node <- backbone_node + 2
        if (reconnect_node <= 10) {
          last_detour <- detour_start + detour_length - 1
          edge_list[[edge_idx]] <- c(last_detour, reconnect_node, "entry")
          edge_idx <- edge_idx + 1
          edge_list[[edge_idx]] <- c(reconnect_node, last_detour, "entry")
          edge_idx <- edge_idx + 1
        }
        
        detour_start <- detour_start + detour_length
      }
      
      # Shortcut: 3 ↔ 29 ↔ 7
      shortcut_node <- 29
      for (e in list(c(3, shortcut_node), c(shortcut_node, 3),
                     c(shortcut_node, 7), c(7, shortcut_node))) {
        edge_list[[edge_idx]] <- c(e[1], e[2], "shortcut")
        edge_idx <- edge_idx + 1
      }
      
      edges_df <- do.call(rbind, lapply(seq_along(edge_list), function(i) {
        e <- edge_list[[i]]
        data.frame(from = as.integer(e[1]), to = as.integer(e[2]), 
                   type = e[3], edge_idx = i)
      }))
      
      g <- make_empty_graph(n = N_NODES, directed = TRUE)
      for (i in 1:nrow(edges_df)) {
        g <- add_edges(g, c(edges_df$from[i], edges_df$to[i]))
      }
      E(g)$type <- edges_df$type
      E(g)$edge_idx <- edges_df$edge_idx
      
      return(list(graph = g, edges_df = edges_df))
    }
    
    graph_data <- create_graph_structure()
    g <- graph_data$graph
    edges_df <- graph_data$edges_df
    
    # Shared layout for consistency
    set.seed(42)
    shared_layout <- layout_with_fr(g, niter = 2000)
    
    # ========================================================================
    # PLOTTING FUNCTION
    # ========================================================================
    
    plot_graph_with_probs <- function(g, edges_df, probs_df, model_name, planner_name, 
                                       gen, output_dir, layout_cache) {
      
      probs_subset <- probs_df |>
        filter(model == model_name, planner == planner_name, generation == gen)
      
      if (nrow(probs_subset) == 0) {
        cat(sprintf("  Skipping %s/%s/gen%d (no data)\n", model_name, planner_name, gen))
        return()
      }
      
      edge_probs <- edges_df |>
        left_join(probs_subset, by = "edge_idx") |>
        mutate(prob = ifelse(is.na(prob), 0.5, prob))
      
      # Visual scaling for maximum distinction
      PROB_MIN <- 0.05
      PROB_MAX <- 0.95
      
      edge_probs <- edge_probs |>
        mutate(
          norm_prob = pmax(0, pmin(1, (prob - PROB_MIN) / (PROB_MAX - PROB_MIN))),
          width = 0.3 + (norm_prob^0.2) * 10,
          alpha = 0.2 + norm_prob * 0.8
        )
      
      # Set edge attributes - edges are in order, so just use directly
      E(g)$width <- edge_probs$width
      E(g)$alpha <- edge_probs$alpha
      E(g)$prob <- edge_probs$prob
      E(g)$etype <- edge_probs$type
      
      # Create colors with alpha (adjustcolor is not vectorized, use rgb directly)
      E(g)$color <- sapply(1:nrow(edge_probs), function(i) {
        alpha_val <- edge_probs$alpha[i]
        edge_type <- edge_probs$type[i]
        if (edge_type == "backbone") {
          rgb(33/255, 102/255, 172/255, alpha_val)  # #2166AC
        } else if (edge_type == "shortcut") {
          rgb(77/255, 175/255, 74/255, alpha_val)   # #4DAF4A
        } else if (edge_type == "entry") {
          rgb(152/255, 78/255, 163/255, alpha_val)  # #984EA3 (purple)
        } else if (edge_type == "continuation") {
          rgb(178/255, 24/255, 43/255, alpha_val)   # #B2182B (red)
        } else {
          rgb(178/255, 24/255, 43/255, alpha_val)   # #B2182B (fallback)
        }
      })
      
      # Plot
      filename <- sprintf("%s/%s_%s_gen%d.png", output_dir, model_name, planner_name, gen)
      png(filename, width = 2000, height = 2000, res = 200, bg = "white")
      
      par(mar = c(2, 2, 4, 2), family = "sans")
      plot(g, 
           layout = layout_cache,
           edge.width = E(g)$width,
           edge.color = E(g)$color,
           edge.arrow.size = 0.3,
           edge.arrow.width = 1.2,
           vertex.size = 8,
           vertex.color = "white",
           vertex.frame.color = "gray50",
           vertex.label = V(g)$name,
           vertex.label.color = "black",
           vertex.label.cex = 0.7,
           vertex.label.font = 2,
           main = "",
           sub = "")
      title(main = sprintf("%s - %s (Gen %d)", 
                          stringr::str_to_title(model_name), 
                          stringr::str_replace_all(planner_name, "_", " "), 
                          gen),
            sub = sprintf("Edge probs: min=%.2f, max=%.2f, mean=%.2f",
                         min(edge_probs$prob), max(edge_probs$prob), 
                         mean(edge_probs$prob)),
            adj = 0, family = "serif", font.main = 2, cex.main = 1.3, cex.sub = 0.9)
      
      dev.off()
      cat(sprintf("  → %s\n", filename))
    }
    
    # Generate all plots
    cat("\nGenerating graph visualizations...\n")
    
    models <- unique(df_avg$model)
    planners <- unique(df_avg$planner)
    
    for (model_name in models) {
      for (planner_name in planners) {
        cat(sprintf("\n%s - %s:\n", model_name, planner_name))
        for (gen in gens_to_plot) {
          plot_graph_with_probs(g, edges_df, df_avg, model_name, planner_name, 
                                 gen, OUTPUT_DIR, shared_layout)
        }
      }
    }
    
    cat("\n✓ Graph visualizations complete!\n")
    invisible(NULL)
    """
    return nothing
end

# ============================================================================
# EDGE TRAJECTORY PLOTS (spaghetti plot)
# ============================================================================

"""
    create_edge_trajectory_plot()

Create a spaghetti plot showing individual edge probability trajectories over generations.
Faceted by planner and model (selection/pedagogical).
"""
function create_edge_trajectory_plot()
    R"""
    library(tidyverse)
    library(ggplot2)
    
    CSV_FILE <- "plots/edge_probs.csv"
    
    cat("Loading edge probability data for trajectory plot...\n")
    df <- read_csv(CSV_FILE, col_types = "cciiid", show_col_types = FALSE)
    
    # Average across seeds for each model/planner/generation/edge
    df_avg <- df |>
      group_by(model, planner, generation, edge_idx) |>
      summarise(prob = mean(probability), .groups = "drop")
    
    # Load graph structure to get edge types
    # We'll reconstruct the graph structure to classify edges
    # This matches create_detour_trap_graph in Julia
    
    # Reconstruct edge list in same order as Julia
    edge_list <- list()
    edge_idx <- 1
    
    # Backbone: 1 → 2 → ... → 10 (bidirectional)
    for (i in 1:9) {
      edge_list[[edge_idx]] <- list(from=i, to=i+1, type="backbone")
      edge_idx <- edge_idx + 1
      edge_list[[edge_idx]] <- list(from=i+1, to=i, type="backbone")
      edge_idx <- edge_idx + 1
    }
    
    # Detour traps
    detour_start <- 11
    detour_configs <- list(
      list(backbone_node = 2, detour_length = 4),
      list(backbone_node = 4, detour_length = 5),
      list(backbone_node = 6, detour_length = 4),
      list(backbone_node = 8, detour_length = 5)
    )
    
    for (config in detour_configs) {
      backbone_node <- config$backbone_node
      detour_length <- config$detour_length
      first_detour <- detour_start
      
      # Entry (purple, 0.6 cost)
      edge_list[[edge_idx]] <- list(from=backbone_node, to=first_detour, type="entry")
      edge_idx <- edge_idx + 1
      edge_list[[edge_idx]] <- list(from=first_detour, to=backbone_node, type="entry")
      edge_idx <- edge_idx + 1
      
      # Continuation (red, 2.0 cost)
      for (j in 1:(detour_length-1)) {
        edge_list[[edge_idx]] <- list(from=detour_start + j - 1, to=detour_start + j, type="continuation")
        edge_idx <- edge_idx + 1
        edge_list[[edge_idx]] <- list(from=detour_start + j, to=detour_start + j - 1, type="continuation")
        edge_idx <- edge_idx + 1
      }
      
      # Reconnect (entry edges)
      reconnect_node <- backbone_node + 2
      if (reconnect_node <= 10) {
        last_detour <- detour_start + detour_length - 1
        edge_list[[edge_idx]] <- list(from=last_detour, to=reconnect_node, type="entry")
        edge_idx <- edge_idx + 1
        edge_list[[edge_idx]] <- list(from=reconnect_node, to=last_detour, type="entry")
        edge_idx <- edge_idx + 1
      }
      
      detour_start <- detour_start + detour_length
    }
    
    # Shortcut: 3 ↔ 29 ↔ 7
    shortcut_node <- 29
    for (e in list(c(3, shortcut_node), c(shortcut_node, 3),
                   c(shortcut_node, 7), c(7, shortcut_node))) {
      edge_list[[edge_idx]] <- list(from=e[1], to=e[2], type="shortcut")
      edge_idx <- edge_idx + 1
    }
    
    # Create mapping from edge_idx to edge type
    edge_type_map <- setNames(
      sapply(edge_list, function(x) x$type),
      1:length(edge_list)
    )
    
    df_avg <- df_avg |>
      mutate(
        edge_type = ifelse(edge_idx <= length(edge_type_map), 
                          edge_type_map[edge_idx], 
                          "unknown"),
        edge_type = factor(edge_type, levels = c("backbone", "shortcut", "entry", "continuation"))
      )
    
    # Aggregate across all trajectories to get overall trendline per edge type
    df_trend <- df_avg |>
      group_by(model, planner, generation, edge_type) |>
      summarise(
        mean_prob = mean(prob),
        .groups = "drop"
      )
    
    # Create the plot
    p <- df_avg |>
      ggplot(aes(x = generation, y = prob, group = edge_idx, color = edge_type)) +
      # Spaghetti plots with reduced alpha
      geom_line(alpha = 0.25, linewidth = 0.2) +
      # Overlay overall trendline (aggregated across all trajectories)
      geom_line(
        data = df_trend,
        aes(x = generation, y = mean_prob, group = edge_type, color = edge_type),
        inherit.aes = FALSE,
        linewidth = 1.5,
        alpha = 1.0
      ) +
      facet_grid(model ~ planner, labeller = labeller(
        model = c("selection" = "Selection", "pedagogical" = "Pedagogical")
      )) +
      scale_color_manual(
        values = c("backbone" = "#2166AC", "shortcut" = "#4DAF4A", 
                   "entry" = "#984EA3", "continuation" = "#B2182B"),
        name = "Edge Type"
      ) +
      scale_y_continuous(
        limits = c(0, 1),
        labels = scales::percent,
        name = "Edge Probability"
      ) +
      scale_x_continuous(name = "Generation") +
      labs(
        title = "Individual Edge Probability Trajectories",
        subtitle = "Thin lines: individual edges. Thick lines: overall trend aggregated across all edges of each type."
      ) +
      theme_bw(base_size = 10) +
      theme(
        legend.position = "bottom",
        strip.text = element_text(size = 8),
        axis.text.x = element_text(size = 7),
        axis.text.y = element_text(size = 7),
        plot.title = element_text(size = 12, face = "bold", hjust = 0, family = "serif"),
        plot.subtitle = element_text(size = 9, hjust = 0, family = "sans"),
        text = element_text(family = "sans")
      )
    
    ggsave("plots/edge_trajectories.png", p, width = 12, height = 6, dpi = 150)
    cat("  → plots/edge_trajectories.png\n")
    cat("✓ Edge trajectory plot complete!\n")
    invisible(NULL)
    """
    return nothing
end

# ============================================================================
# SIMPLIFIED GRAPH VISUALIZATION (using ggraph)
# ============================================================================

"""
    plot_simplified_graph(results, main_path_mask, shortcut_mask, edges_vec, 
                          model_name, planner_name, gen; output_dir="plots/graphs")

Create a ggraph visualization of the simplified graph structure showing edge inclusion probabilities.

Parameters:
- results: SimulationResults containing evolution histories
- main_path_mask: BitVector marking main path edges
- shortcut_mask: BitVector marking shortcut edges  
- edges_vec: Vector of edges in the graph
- model_name: "selection" or "pedagogical"
- planner_name: Symbol like :bestfirst_fwd
- gen: Generation to plot
- output_dir: Directory to save plot
"""
function plot_simplified_graph(results, main_path_mask::BitVector, shortcut_mask::BitVector,
                               edges_vec, model_name::String, planner_name::Symbol, gen::Int;
                               output_dir::String="plots/graphs", cost_per_node::Float64=0.1)
    # Get edge probabilities for this model/planner/generation
    histories = model_name == "selection" ? results.selection : results.pedagogical
    if !haskey(histories, planner_name) || isempty(histories[planner_name])
        @warn "No data for $model_name/$planner_name"
        return nothing
    end
    
    # Average across seeds
    gen_idx = findfirst(g -> g == gen, histories[planner_name][1].generations)
    if gen_idx === nothing
        @warn "Generation $gen not found in history"
        return nothing
    end
    
    edge_probs = [mean([h.edge_probs[gen_idx][i] for h in histories[planner_name]]) 
                   for i in 1:length(edges_vec)]
    
    # Prepare data for R
    from_nodes = Int[]
    to_nodes = Int[]
    edge_types = String[]
    probs = Float64[]
    edge_indices = Int[]
    
    for (i, e) in enumerate(edges_vec)
        push!(from_nodes, src(e))
        push!(to_nodes, dst(e))
        if shortcut_mask[i]
            push!(edge_types, "shortcut")
        elseif main_path_mask[i]
            push!(edge_types, "main_path")
        else
            push!(edge_types, "goal")
        end
        push!(probs, edge_probs[i])
        push!(edge_indices, i)
    end
    
    # Get unique nodes
    all_nodes = unique(vcat(from_nodes, to_nodes))
    n_nodes = length(all_nodes)
    
    # Convert Symbol to String for R
    planner_name_str = string(planner_name)
    
    @rput from_nodes to_nodes edge_types probs edge_indices all_nodes n_nodes model_name planner_name_str gen output_dir cost_per_node
    
    R"""
    library(igraph)
    library(ggraph)
    library(ggplot2)
    library(dplyr)
    
    # Create edge data frame
    edges_df <- data.frame(
        from = match(from_nodes, all_nodes),
        to = match(to_nodes, all_nodes),
        type = edge_types,
        prob = probs,
        edge_idx = edge_indices
    )
    
    # Create node data frame
    nodes_df <- data.frame(
        id = 1:n_nodes,
        name = as.character(all_nodes)
    )
    
    # Create igraph object
    g <- graph_from_data_frame(edges_df, vertices = nodes_df, directed = TRUE)
    
    # Use linear layout with manual node positions
    # Main path: 1 -> 2 -> 3 -> 4 (horizontal, bottom)
    # Shortcut: 1 -> 5 -> 6 -> 7 (arc above main path)
    # Goals: 4 -> 7, 8, 9 (fan out from 4)
    
    layout_coords <- matrix(0, nrow = n_nodes, ncol = 2)
    for (i in 1:n_nodes) {
        node_id <- all_nodes[i]
        if (node_id == 1) {
            layout_coords[i, ] <- c(0, 0)  # Start
        } else if (node_id == 2) {
            layout_coords[i, ] <- c(1, 0)  # Main path
        } else if (node_id == 3) {
            layout_coords[i, ] <- c(2, 0)  # Main path
        } else if (node_id == 4) {
            layout_coords[i, ] <- c(3, 0)  # Hub - branches to goals
        } else if (node_id == 5) {
            layout_coords[i, ] <- c(0.5, 1)  # Shortcut start (arc above)
        } else if (node_id == 6) {
            layout_coords[i, ] <- c(1.5, 1.2)  # Shortcut middle (arc)
        } else if (node_id == 7) {
            layout_coords[i, ] <- c(3, 1)  # Shortcut end (converges with goal from 4)
        } else {
            # Goal nodes 8, 9, 10, ... arranged from node 4
            goal_idx <- node_id - 7  # 8->1, 9->2, 10->3, etc.
            if (goal_idx == 1) {
                # Node 8: to the right of 4
                layout_coords[i, ] <- c(4, 0)
            } else if (goal_idx == 2) {
                # Node 9: below 4
                layout_coords[i, ] <- c(3, -0.5)
            } else {
                # Additional goals: continue pattern
                layout_coords[i, ] <- c(3 + (goal_idx - 1) * 0.5, 0 - (goal_idx - 1) * 0.3)
            }
        }
    }
    
    # Add edge attributes to graph
    # Width: 0 -> 0.3 (very thin), 0.5 -> 1.0 (somewhat thin), 1.0 -> 3.0 (thick)
    E(g)$width <- 0.3 + probs * 2.7
    # Alpha: 0 -> 0.2 (very transparent), 0.5 -> 0.5, 1.0 -> 1.0 (opaque)
    E(g)$alpha <- 0.2 + probs * 0.8
    E(g)$color <- ifelse(edge_types == "main_path", "#2166AC",
                        ifelse(edge_types == "shortcut", "#4DAF4A",
                              ifelse(edge_types == "goal", "#984EA3", "#666666")))
    E(g)$prob <- probs
    
    # Create plot
    # Rename bestfirst to Dijkstra, keep direction
    planner_label <- stringr::str_replace_all(planner_name_str, "_", " ")
    planner_label <- stringr::str_replace(planner_label, "bestfirst", "Dijkstra")
    planner_label <- stringr::str_replace(planner_label, "greedy", "Greedy")
    model_label <- stringr::str_to_title(model_name)
    
    # Calculate edge midpoints for labels
    edge_midpoints <- data.frame(
        x = numeric(nrow(edges_df)),
        y = numeric(nrow(edges_df)),
        label = sprintf("%.2f", edges_df$prob)
    )
    for (i in 1:nrow(edges_df)) {
        from_idx <- edges_df$from[i]
        to_idx <- edges_df$to[i]
        from_coords <- layout_coords[from_idx, ]
        to_coords <- layout_coords[to_idx, ]
        edge_midpoints$x[i] <- (from_coords[1] + to_coords[1]) / 2
        edge_midpoints$y[i] <- (from_coords[2] + to_coords[2]) / 2
    }
    
    p <- ggraph(g, layout = layout_coords) +
        geom_edge_arc(
            aes(width = prob, alpha = alpha, color = color),
            curvature = 0.3,
            arrow = arrow(length = unit(3, "mm"), type = "closed"),
            end_cap = circle(4, "mm"),
            start_cap = circle(4, "mm")
        ) +
        geom_text(
            data = edge_midpoints,
            aes(x = x, y = y, label = label),
            inherit.aes = FALSE,
            color = "black",
            size = 3,
            fontface = "bold"
        ) +
        geom_node_point(size = 12, color = "white", fill = "#333333", shape = 21, stroke = 2) +
        geom_node_text(aes(label = name), size = 4, fontface = "bold") +
        scale_edge_width_continuous(range = c(0.3, 3.0), guide = "none") +
        scale_edge_alpha_continuous(range = c(0.2, 1.0), guide = "none") +
        scale_edge_color_identity() +
        labs(
            title = sprintf("Generation %d", gen),
            subtitle = sprintf("%s\n%s\nPlanning cost %.2f",
                             model_label, planner_label, $cost_per_node)
        ) +
        theme_void(base_size = 12) +
        theme(
            plot.title = element_text(face = "bold", hjust = 0, margin = margin(b = 5), family = "serif"),
            plot.subtitle = element_text(hjust = 0, margin = margin(b = 10), family = "sans"),
            text = element_text(family = "sans"),
            plot.margin = margin(20, 20, 20, 20)
        )
    
    # Save plot
    dir.create(output_dir, showWarnings = FALSE, recursive = TRUE)
    filename <- sprintf("%s/%s_%s_gen%d.png", output_dir, model_name, planner_name_str, gen)
    ggsave(filename, p, width = 6, height = 4.5, dpi = 150, bg = "white")
    cat(sprintf("  → %s\n", filename))
    
    invisible(NULL)
    """
    
    return nothing
end

"""
    create_simplified_graph_plots(results, main_path_mask, shortcut_mask, edges_vec, config;
                                   gens_to_plot=3, output_dir="plots/graphs")

Create ggraph visualizations for the simplified graph at specified generations.

gens_to_plot can be:
- An Int: number of graphs to generate (will evenly space from 0 to n_gen)
- A Vector{Int}: specific generations to plot
"""
function create_simplified_graph_plots(results, main_path_mask::BitVector, shortcut_mask::BitVector,
                                      edges_vec, config::SimplifiedGraphConfig;
                                      gens_to_plot::Union{Int, Vector{Int}}=3, output_dir::String="plots/graphs")
    if gens_to_plot isa Int
        n_graphs = gens_to_plot
        if n_graphs <= 1
            gens_to_plot_vec = [0]
        else
            step = config.n_gen ÷ (n_graphs - 1)
            gens_to_plot_vec = [i * step for i in 0:(n_graphs-1)]
            # Ensure final generation is included
            if gens_to_plot_vec[end] != config.n_gen
                gens_to_plot_vec[end] = config.n_gen
            end
        end
    else
        gens_to_plot_vec = gens_to_plot
    end
    
    println("Generating simplified graph visualizations...")
    for planner in config.planners
        for model_name in ["selection", "pedagogical"]
            for gen in gens_to_plot_vec
                plot_simplified_graph(results, main_path_mask, shortcut_mask, edges_vec,
                                     model_name, planner, gen; output_dir=output_dir, cost_per_node=config.cost_per_node)
            end
        end
    end
    println("✓ Simplified graph visualizations complete!")
    return nothing
end

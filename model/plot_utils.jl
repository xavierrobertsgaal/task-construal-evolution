"""
Plotting utilities for cultural evolution simulations.

This module provides all visualization functions using R via RCall:
1. Line plots showing edge retention over generations
2. Graph visualizations showing edge probabilities by generation
"""

using RCall

export create_plots, create_graph_plots, create_edge_trajectory_plot

# ============================================================================
# LINE PLOTS (edge retention over generations)
# ============================================================================

"""
    create_plots(data)

Generate line plots showing edge retention over generations.
Requires: data from collect_plot_data()
"""
function create_plots(data)
    gen = [d.gen for d in data]
    model = [d.model for d in data]
    algo = [d.algo for d in data]
    dir = [d.direction for d in data]
    edge = [d.edge_type for d in data]
    mn = [d.mean for d in data]
    se = [d.se for d in data]
    
    R"""
    library(ggplot2)
    library(dplyr)
    
    df <- data.frame(generation=$gen, model=$model, algorithm=$algo, 
                     direction=$dir, edge_type=$edge, mean=$mn, se=$se)
    df$planner <- paste(df$algorithm, df$direction, sep="_")
    df$planner[df$algorithm == "random"] <- "random"
    df$edge_type <- factor(df$edge_type, levels=c("backbone", "shortcut", "entry", "continuation"))
    
    # Selection evolution by planner
    p1 <- df |> filter(model == "selection") |>
        ggplot(aes(x=generation, y=mean, color=edge_type, fill=edge_type)) +
        geom_ribbon(aes(ymin=pmax(0, mean-se), ymax=pmin(1, mean+se)), alpha=0.2, color=NA) +
        geom_line(linewidth=0.8) +
        facet_wrap(~planner, ncol=3) +
        scale_color_manual(values=c("backbone"="#2166AC", "shortcut"="#4DAF4A", "entry"="#984EA3", "continuation"="#B2182B")) +
        scale_fill_manual(values=c("backbone"="#2166AC", "shortcut"="#4DAF4A", "entry"="#984EA3", "continuation"="#B2182B")) +
        scale_y_continuous(limits=c(0, 1), labels=scales::percent) +
        labs(x="Generation", y="Edge Retention", title="Selection Model",
             color="Edge Type", fill="Edge Type") +
        theme_bw(base_size=11) + theme(legend.position="bottom")
    ggsave("plots/selection_evolution.png", p1, width=10, height=6, dpi=150)
    
    # Model comparison (forward planners only)
    p2 <- df |> 
        filter(algorithm %in% c("greedy", "bestfirst"), direction == "forward") |>
        mutate(model_label = ifelse(model == "selection", "Selection", "Pedagogical")) |>
        ggplot(aes(x=generation, y=mean, color=edge_type, linetype=model_label)) +
        geom_line(linewidth=0.8) +
        facet_wrap(~algorithm, ncol=2) +
        scale_color_manual(values=c("backbone"="#2166AC", "shortcut"="#4DAF4A", "entry"="#984EA3", "continuation"="#B2182B")) +
        scale_y_continuous(limits=c(0, 1), labels=scales::percent) +
        labs(x="Generation", y="Edge Retention", title="Selection vs Pedagogical",
             color="Edge Type", linetype="Model") +
        theme_bw(base_size=11) + theme(legend.position="bottom")
    ggsave("plots/model_comparison.png", p2, width=8, height=4, dpi=150)
    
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
function create_graph_plots(n_gen::Int)
    gens_to_plot = [0, n_gen ÷ 2, n_gen]
    
    R"""
    library(tidyverse)
    library(igraph)
    
    CSV_FILE <- "plots/edge_probs.csv"
    OUTPUT_DIR <- "plots/graphs"
    N_NODES <- 29
    
    dir.create(OUTPUT_DIR, showWarnings = FALSE, recursive = TRUE)
    
    cat("Loading edge probability data...\n")
    df <- read_csv(CSV_FILE, col_types = "cciiid", show_col_types = FALSE)
    
    gens_to_plot <- c($gens_to_plot)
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
      
      par(mar = c(2, 2, 4, 2))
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
           main = sprintf("%s - %s (Gen %d)", 
                          stringr::str_to_title(model_name), 
                          stringr::str_replace_all(planner_name, "_", " "), 
                          gen),
           sub = sprintf("Edge probs: min=%.2f, max=%.2f, mean=%.2f",
                        min(edge_probs$prob), max(edge_probs$prob), 
                        mean(edge_probs$prob)),
           cex.main = 1.3, cex.sub = 0.9)
      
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
        plot.title = element_text(size = 12, face = "bold"),
        plot.subtitle = element_text(size = 9)
      )
    
    ggsave("plots/edge_trajectories.png", p, width = 16, height = 8, dpi = 150)
    cat("  → plots/edge_trajectories.png\n")
    cat("✓ Edge trajectory plot complete!\n")
    invisible(NULL)
    """
    return nothing
end

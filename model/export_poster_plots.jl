using DataFrames
using JLD2
using RCall
using Statistics

const REQUESTED_EXPORTS = Dict(
    "advantage" => Set([
        "2tasks_evolution_trajectory_lambda_0.5_k_4_vary_task_prob_advantage",
        "2tasks_evolution_trajectory_task_prob_g2_0.2_k_4_vary_lambda_advantage",
        "2tasks_heatmap_p_shortcut_lambda_rare_prob_advantage",
        "2tasks_heatmap_p_include_shortcut_k_utility_lambda0.5_advantage",
    ]),
    "disadvantage" => Set([
        "2tasks_evolution_trajectory_lambda_0.5_k_4_vary_task_prob_disadvantage",
        "2tasks_evolution_trajectory_task_prob_g2_0.9_k_4_vary_lambda_disadvantage",
        "2tasks_heatmap_p_shortcut_lambda_rare_prob_disadvantage",
        "2tasks_heatmap_p_include_shortcut_k_utility_lambda0.5_disadvantage",
    ]),
)

function export_plot(plot_name::AbstractString, width::Real, height::Real)
    base = "plots/$(plot_name)"
    @rput base width height
    R"""
    ggsave(paste0(base, ".pdf"), plot = last_plot(), device = cairo_pdf,
           width = width, height = height, units = "in", family = "Inter")
    ggsave(paste0(base, ".svg"), plot = last_plot(), device = svg,
           width = width, height = height, units = "in")
    """
end

function plot_run(run_id::AbstractString)
    label_term = run_id == "disadvantage" ? "Backup" : "Shortcut"
    p_task_label = run_id == "advantage" ? "Pr(swimmer)" : "Pr(afraid of heights)"
    fill_high = run_id == "disadvantage" ? "#31A354" : "red"
    abline_color = "black"

    df_full = load("df_full_2tasks_$(run_id).jld2")["df_full"]
    df_fixation = select(df_full, Not(:trajectory))

    @rput run_id label_term p_task_label fill_high abline_color
    R"""
    library(ggplot2)
    library(viridis)

    wrap_title <- function(x) paste(strwrap(x, width = 42), collapse = "\n")

    theme_set(
      theme_bw(base_family = "Inter") +
      theme(
        text = element_text(family = "Inter"),
        plot.title = element_text(face = "plain", lineheight = 1.1),
        legend.title = element_text(face = "plain")
      )
    )
    """

    if "2tasks_evolution_trajectory_lambda_0.5_k_4_vary_task_prob_$(run_id)" in REQUESTED_EXPORTS[run_id]
        lambda = 0.5
        k = 4
        task_prob_vals = [0.1, 0.3, 0.5, 0.7, 0.9]
        sub = filter(row -> row.λ == lambda && row.k == k && row.task_probs[2] in task_prob_vals, df_full)
        df_plot = DataFrame([
            (lambda = row.λ, k = row.k, task2_prob = row.task_probs[2],
             generation = gen - 1, frequency = row.trajectory[gen])
            for row in eachrow(sub) if row.construal == "full" for gen in 1:length(row.trajectory)
        ])
        @rput df_plot lambda k
        R"""
        ggplot(df_plot, aes(x = generation, y = frequency, color = as.factor(task2_prob))) +
          geom_line(linewidth = 0.8) +
          labs(x = "Generation", y = paste0("Pr(Include ", label_term, ") in population"),
               title = wrap_title(paste0(label_term, ": Equilibrium as ", p_task_label, " varies"))) +
          coord_cartesian(xlim = c(0, 15)) +
          scale_color_viridis_d(option = "cividis", name = p_task_label)
        """
        export_plot("2tasks_evolution_trajectory_lambda_$(lambda)_k_$(k)_vary_task_prob_$(run_id)", 4.5, 3)
    end

    varying_lambda_plot_name = run_id == "advantage" ?
        "2tasks_evolution_trajectory_task_prob_g2_0.2_k_4_vary_lambda_$(run_id)" :
        "2tasks_evolution_trajectory_task_prob_g2_0.9_k_4_vary_lambda_$(run_id)"
    if varying_lambda_plot_name in REQUESTED_EXPORTS[run_id]
        lambda_vals = [0.1, 0.3, 0.5, 0.7, 0.9]
        k = 4
        task_prob = run_id == "advantage" ? [0.8, 0.2] : [0.1, 0.9]
        sub = filter(row -> row.k == k && row.task_probs == task_prob && row.λ in lambda_vals, df_full)
        df_plot = DataFrame([
            (lambda = row.λ, k = row.k, task2_prob = row.task_probs[2],
             generation = gen - 1, frequency = row.trajectory[gen])
            for row in eachrow(sub) if row.construal == "full" for gen in 1:length(row.trajectory)
        ])
        @rput df_plot k task_prob lambda_vals
        R"""
        ggplot(df_plot, aes(x = generation, y = frequency, color = as.factor(lambda))) +
          geom_line(linewidth = 0.8) +
          labs(x = "Generation", y = paste0("Pr(Include ", label_term, ") in population"),
               title = wrap_title(paste0(label_term, ": Equilibrium as cognitive cost varies"))) +
          coord_cartesian(xlim = c(0, 15)) +
          scale_color_viridis_d(option = "cividis", name = "Cognitive cost")
        """
        export_plot("2tasks_evolution_trajectory_task_prob_g2_$(task_prob[2])_k_$(k)_vary_lambda_$(run_id)", 4.5, 3)
    end

    if "2tasks_heatmap_p_shortcut_lambda_rare_prob_$(run_id)" in REQUESTED_EXPORTS[run_id]
        df_heat = filter(row -> row.construal == "full", df_fixation)
        df_heat = select(df_heat, :λ, :task_probs, :freq_end)
        df_heat.freq_full = df_heat.freq_end
        df_heat.rare_task_prob = getindex.(df_heat.task_probs, 2)
        df_heat.lambda = df_heat.λ
        df_heat = combine(
            groupby(select(df_heat, :lambda, :rare_task_prob, :freq_full), [:lambda, :rare_task_prob]),
            :freq_full => mean => :freq_full,
        )
        @rput df_heat
        R"""
        ggplot(df_heat, aes(x = lambda, y = rare_task_prob, fill = freq_full)) +
          geom_tile() +
          geom_abline(slope = 1, intercept = 0, linetype = "dashed", color = abline_color) +
          scale_fill_gradient(low = "white", high = fill_high, limits = c(0, 1),
                              name = paste0("Pr(Include ", label_term, ")")) +
          scale_y_continuous(limits = c(0, 1), breaks = c(0, 0.25, 0.5, 0.75, 1)) +
          scale_x_continuous(limits = c(0, 1), breaks = seq(0.0, 1.0, by = 0.25)) +
          labs(x = "Cognitive cost", y = p_task_label,
               title = wrap_title(paste0("Pr(Include ", label_term, ") at equilibrium")))
        """
        export_plot("2tasks_heatmap_p_shortcut_lambda_rare_prob_$(run_id)", 4.5, 3)
    end

    if "2tasks_heatmap_p_include_shortcut_k_utility_lambda0.5_$(run_id)" in REQUESTED_EXPORTS[run_id]
        df_heat_05 = filter(row -> row.construal == "full" && row.λ == 0.5, df_fixation)
        df_heat_05 = select(df_heat_05, :k, :task_probs, :freq_end)
        df_heat_05.freq_full = df_heat_05.freq_end
        df_heat_05.rare_task_prob = getindex.(df_heat_05.task_probs, 2)
        df_heat_05.vor_differential = df_heat_05.rare_task_prob .- 0.5
        df_heat_05 = select(df_heat_05, :k, :vor_differential, :freq_full)
        @rput df_heat_05
        R"""
        ggplot(df_heat_05, aes(x = k, y = vor_differential, fill = freq_full)) +
          geom_tile() +
          scale_fill_gradient(low = "white", high = fill_high, limits = c(0, 1),
                              name = paste0("Pr(Include ", label_term, ")")) +
          scale_y_continuous(limits = c(-0.5, 0.5)) +
          geom_hline(yintercept = 0, linetype = "dashed", color = abline_color) +
          labs(x = "Social interaction rate", y = paste0("VOR(", label_term, ") - VOR(No ", label_term, ")"),
               title = wrap_title(paste0("Pr(Include ", label_term, ") at equilibrium (cognitive cost = 0.5)"))) +
          scale_x_continuous(breaks = seq(1, 10, by = 1))
        """
        export_plot("2tasks_heatmap_p_include_shortcut_k_utility_lambda0.5_$(run_id)", 5, 3.5)
    end
end

foreach(plot_run, ["advantage", "disadvantage"])

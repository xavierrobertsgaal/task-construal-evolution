using Distributed
using RCall
using JLD2
using CSV
nprocs() == 1 && addprocs()
@everywhere begin
    include("evolution.jl")
    include("utils.jl")
    using DataFrames
    using StatsBase
    using LinearAlgebra
end


# Selection is "best of k" over (construal, task) draws. Full beats partial only on the rare task (task 2): fitness (full, task2) = -1-c > -2 = (partial, *). That outcome has prob ≈ freq_full * 0.2 (only 10% when freq is uniform). So with small k we rarely see it; the max in the sample is usually -2 (partial), so partial is selected more often until k is large enough that at least one (full, task2) draw is likely. Hence full can have higher expected fitness (c < 0.2) but still lose at equilibrium when k < 7.

# %% -------- Model parameters

RUN_ID = "disadvantage" # used in all output filenames
const LABEL_TERM = RUN_ID == "disadvantage" ? "Backup" : "Shortcut"

const CONSTRUAL_NAMES_2 = ["full", "partial"]
action_utility = RUN_ID == "disadvantage" ? [
    -2.0 -2.0 # full map when you are disadvantaged
    -2.0 -3.0 # partial map when you are disadvantaged
] : [
    -2.0 -1.0 # full map
    -2.0 -2.0 # partial map
]
const representation_cost = [1.0, 0.0]
const n_gens = 100
const n_construals = length(representation_cost)
const mutation = uniform_mutation(n_construals, 0.05)
const freq_uniform = ones(n_construals) / n_construals

# %% --------

params = grid(
    σ = 0.1,
    task_probs = [[0.05, 0.95], [0.1, 0.9], [0.2, 0.8], [0.3, 0.7], [0.4, 0.6], [0.5, 0.5], [0.6, 0.4], [0.7, 0.3], [0.8, 0.2], [0.9, 0.1], [0.95, 0.05]],
    num_tasks = 1,
    λ = collect(0.0:0.05:1.05),
    k = collect(1:10)
)

data_prefix = "df_full_2tasks_$(RUN_ID)"
df_full = DataFrame()
if isfile("$(data_prefix).jld2")
    df_full = load("$(data_prefix).jld2")["df_full"]
    params_already_run = unique(select(df_full, [:σ, :task_probs, :num_tasks, :λ, :k]))
    params_to_run = antijoin(DataFrame(params), params_already_run, on=[:σ, :task_probs, :num_tasks, :λ, :k])
    params = [ (; row...) for row in eachrow(params_to_run) ]
end

println("Running $(length(params)) simulations")

if !isempty(params)
    df_new = dataframe(params, parallel=true) do param
        m_pt = ConstrualTaskModel(;
            task_prob=param.task_probs,
            num_tasks=param.num_tasks,
            action_utility=action_utility,
            representation_cost=representation_cost,
            λ=param.λ,
            k=float(param.k),
            max_type=:poisson,
            σ_fitness=param.σ,
            mutation=mutation,
            n_generations=n_gens,
        )
        traj_pt = evolve(m_pt, freq_uniform)
        map(1:n_construals) do i
            (; construal = CONSTRUAL_NAMES_2[i], trajectory = traj_pt[i, :], freq_end = traj_pt[i, end], dominant = (maximum(traj_pt[:, end]) - minimum(traj_pt[:, end]) <= 0.05) ? "none_dominate" : CONSTRUAL_NAMES_2[argmin(traj_pt[:, end])])
        end
    end
    df_full = nrow(df_full) > 0 ? vcat(df_full, df_new) : df_new
end
df_fixation = select(df_full, Not(:trajectory))

# save the dataframe to a JLD2 file and the fixation dataframe to a .csv
jldsave("$(data_prefix).jld2"; df_full)
CSV.write("df_fixation_2tasks_$(RUN_ID).csv", df_fixation)

# %% --------

# Prepare parameters for R plotting - look at five values of task_probs for the same lambda and k, only plot the p(include shortcut)

lambda = 0.5
k = 7
sub = filter(row -> row.λ == lambda && row.k == k, df_full)
df_plot = DataFrame([(lambda = row.λ, k = row.k, task2_prob = row.task_probs[2], generation = gen - 1, frequency = row.trajectory[gen]) 
    for row in eachrow(sub) if row.construal == "full" for gen in 1:length(row.trajectory)])
label_term = LABEL_TERM
@rput df_plot lambda k RUN_ID label_term
R"""
library(ggplot2)
ggplot(df_plot, aes(x = generation, y = frequency, color = as.factor(task2_prob))) +
  geom_line(linewidth = 0.8) +
  labs(x = "Generation", y = paste0("P(Include ", label_term, ") in population"), title = paste0(label_term, ": Equilibrium as P(a) varies")) +
  coord_cartesian(xlim = c(0, 100)) +
  scale_color_viridis_d(option = "plasma", name = "P(a)") +
  theme_bw()
ggsave(paste0("plots/2tasks_evolution_trajectory_lambda_",lambda,"_k_",k,"_vary_task_prob_", RUN_ID, ".png"), width = 4.5, height = 3, dpi = 150)
"""

# %% --------

# Now look at five values of lambda for the same k and task_prob; only plot p(include shortcut)
lambda_vals = [0.1, 0.3, 0.5, 0.7, 0.9]
k = 7
task_prob = [0.1, 0.9]
sub = filter(row -> row.k == k && row.task_probs == task_prob && row.λ in lambda_vals, df_full)
df_plot = DataFrame([(lambda = row.λ, k = row.k, task2_prob = row.task_probs[2], generation = gen - 1, frequency = row.trajectory[gen])
    for row in eachrow(sub) if row.construal == "full" for gen in 1:length(row.trajectory)])
@rput df_plot k task_prob lambda_vals RUN_ID label_term
R"""
library(ggplot2)
ggplot(df_plot, aes(x = generation, y = frequency, color = as.factor(lambda))) +
  geom_line(linewidth = 0.8) +
  labs(x = "Generation", y = paste0("P(Include ", label_term, ") in population"), title = paste0(label_term, ": Equilibrium as ψ varies")) +
  coord_cartesian(xlim = c(0, 100)) +
  scale_color_viridis_d(option = "plasma", name = "ψ") +
  theme_bw()
ggsave(paste0("plots/2tasks_evolution_trajectory_task_prob_g2_", task_prob[2], "_k_", k, "_vary_lambda_", RUN_ID, ".png"), width = 4.5, height = 3, dpi = 150)
"""


# %% --------

# Heatmap: p(include shortcut) vs. lambda and rare_task_prob
df_heat = filter(row -> row.construal == "full", df_fixation)
df_heat = select(df_heat, :λ, :task_probs, :freq_end)
df_heat.freq_full = df_heat.freq_end
df_heat.rare_task_prob = getindex.(df_heat.task_probs, 2)
df_heat.lambda = df_heat.λ
df_heat = select(df_heat, :lambda, :rare_task_prob, :freq_full)
@rput df_heat RUN_ID label_term
R"""
library(ggplot2)
p <- ggplot(df_heat, aes(x = lambda, y = as.factor(rare_task_prob), fill = freq_full)) +
  geom_tile() +
  scale_fill_gradient(low = "white", high = "red", limits = c(0, 1), name = paste0("P(Include ", label_term, ")")) +
  labs(x = "ψ", y = "P(a)", title = paste0("P(Include ", label_term, ") at equilibrium")) +
  theme_bw()
ggsave(paste0("plots/2tasks_heatmap_p_shortcut_lambda_rare_prob_", RUN_ID, ".png"), p, width = 4.5, height = 3, dpi = 150)
"""

# %% --------

# Heatmap: p(include shortcut) vs k and utility (num_tasks * rare task prob - lambda)
df_heat = filter(row -> row.construal == "full", df_fixation)
df_heat = select(df_heat, :λ, :k, :num_tasks, :task_probs, :freq_end)
df_heat.freq_full = df_heat.freq_end
df_heat.utility = getindex.(df_heat.task_probs, 2) .* df_heat.num_tasks .- df_heat.λ
df_heat = select(df_heat, Not(:freq_end))
@rput df_heat RUN_ID label_term
R"""
library(ggplot2)
dir.create("plots", showWarnings = FALSE)
p <- ggplot(df_heat, aes(x = k, y = utility, fill = freq_full)) +
  geom_tile() +
  scale_fill_viridis_c(option = "plasma", limits = c(0, 1), name = paste0("P(Include ", label_term, ")")) +
  geom_hline(yintercept = 0, linetype = "dashed", color = "white") +
  labs(x = "λ", y = paste0("VOR(", label_term, ") - VOR(No ", label_term, ")"), title = paste0("P(Include ", label_term, ") at equilibrium")) +
  theme_bw()
ggsave(paste0("plots/2tasks_heatmap_p_include_shortcut_k_utility_", RUN_ID, ".png"), p, width = 7.5, height = 3.75, dpi = 150)
"""

# lambda_vals = collect(-0.05:0.05:1.05)
# k_vals = [1, 2, 3, 5, 7, 9]
# freq_uniform = ones(n_construals) / n_construals



# probs_grid = []
# fitness_grid = []
# traj_grid = []
# for lambda in lambda_vals
#     for k in k_vals
#         m = ConstrualTaskModel(task_prob, num_tasks, action_utility, representation_cost, lambda, k, mutation, 1000)
#         fitness_mat = compute_fitness(m)
#         expected_fitness = fitness_mat * task_prob
#         p = selection_probabilities(m, freq_uniform)
#         for (i, name) in enumerate(CONSTRUAL_NAMES_2)
#             push!(fitness_grid, (c = Float64(c), k = k, construal = name, fitness = expected_fitness[i]))
#             push!(probs_grid, (c = Float64(c), k = k, construal = name, probability = p[i]))
#         end
#             traj = evolve(m, freq_uniform)
#         for (i, name) in enumerate(CONSTRUAL_NAMES_2)
#             for gen in 0:size(traj, 2) - 1
#                 push!(traj_grid, (c = Float64(c), k = k, construal = name, generation = gen, frequency = traj[i, gen + 1]))
#             end
#         end
#     end
# end

# # Verify final-generation frequencies are approximately equal across starting points (for each c, k, construal)
# df_traj = DataFrame(traj_grid)
# last_gen = maximum(df_traj.generation)
# df_last = df_traj[df_traj.generation .== last_gen, :]
# for sub in groupby(df_last, [:c, :k, :construal])
#     freqs = sub.frequency
#     @assert all(isapprox.(freqs, freqs[1]; atol=1e-5)) "final freq differs across starts for (c=$(sub.c[1]), k=$(sub.k[1]), $(sub.construal[1]))"
# end

# # Plot expected fitness for each construal vs c (fitness does not depend on k)
# df_fitness = DataFrame(fitness_grid)
# @rput df_fitness
# R"""
# library(ggplot2)
# ggplot(df_fitness, aes(x = c, y = fitness, color = construal)) +
#   geom_line(linewidth = 1) +
#   labs(x = "c", y = "expected fitness", title = "Expected fitness vs c") +
#   theme_bw()
# ggsave("plots/2tasks_expected_fitness_c.png", width = 10, height = 8, dpi = 150)
# """

# # Plot selection probabilities in the first generation for each construal vs c and k
# df_probs = DataFrame(probs_grid)
# @rput df_probs
# R"""
# library(ggplot2)
# ggplot(df_probs, aes(x = c, y = probability, color = construal)) +
#   geom_line(linewidth = 1) +
#   facet_wrap(~ k, labeller = label_both) +
#   labs(x = "c", y = "probability", title = "First generation selection probabilities vs c and k") +
#   theme_bw()
# ggsave("plots/2tasks_selection_probabilities_c_k.png", width = 10, height = 8, dpi = 150)
# """

# # Per c: construal with highest expected fitness (E[fitness] does not depend on k)
# best_per_c = [let sub = df_fitness[df_fitness.c .== c, :]; (c = c, best = sub.construal[argmax(sub.fitness)]) end for c in c_vals]
# df_best = DataFrame([(c = row.c, k = k, best = row.best) for row in best_per_c for k in k_vals])

# @rput df_traj
# @rput df_best
# R"""
# library(ggplot2)
# ggplot(df_traj, aes(x = generation, y = frequency, color = construal)) +
#   geom_rect(data = df_best, aes(xmin = -Inf, xmax = Inf, ymin = -Inf, ymax = Inf, fill = best), alpha = 0.05, inherit.aes = FALSE) +
#   geom_line(linewidth = 0.8) +
#   facet_grid(k ~ c, labeller = label_both) +
#   labs(x = "generation", y = "frequency", title = "Evolution trajectory", fill = "highest E[fitness]") +
#   theme_bw() +
#   coord_cartesian(xlim = c(0, 100))
# ggsave("plots/2tasks_evolution_trajectory_c_k.png", width = 14, height = 10, dpi = 150)
# """

# # Plot just the evolution trajectory for a single (c, k), i.e., c = 0.15 and k = 3. Plot both construals!
# c = 0.15
# k = 3
# m = ConstrualTaskModel(task_prob, action_utility, representation_cost, Float64(c), k, mutation, 15)
# traj = evolve(m, freq_uniform)
# df_traj_single = DataFrame(generation = 0:size(traj, 2) - 1, frequency = traj[1, :], construal = CONSTRUAL_NAMES_2[1])
# df_traj_single_partial = DataFrame(generation = 0:size(traj, 2) - 1, frequency = traj[2, :], construal = CONSTRUAL_NAMES_2[2])
# df_traj_single = vcat(df_traj_single, df_traj_single_partial)
# @rput df_traj_single
# R"""
# library(ggplot2)
# ggplot(df_traj_single, aes(x = generation, y = frequency, color = construal)) +
#   geom_line(linewidth = 0.8) +
#   labs(x = "Generation", y = "Population proportion", title = "Evolution trajectory (λ = 0.15, k = 3)") +
#   scale_color_manual(values = c("full" = "#F8766D", "partial" = "#00BFC4"), name = "Map type", labels = c("full" = "Full map", "partial" = "Partial map"), guide = guide_legend(position = "top")) +
#   theme_bw() +
#   coord_cartesian(xlim = c(0, 15), ylim = c(0, 1))
# ggsave("plots/2tasks_evolution_single_trajectory.png", width = 6, height = 4, dpi = 300)
# """

# # Phase diagram: fine (c, k) grid, smooth boundary via interpolation
# # E[fitness]: full = -1.8 - c, partial = -2 => fittest is full iff c < 0.2
# c_phase = collect(-0.05:0.01:1.05)
# k_phase = 1:15
# phase_rows = []
# for c in c_phase
#     for k in k_phase
#         m = ConstrualTaskModel(task_prob, action_utility, representation_cost, Float64(c), k, mutation, 1000)
#         traj = evolve(m, freq_uniform)
#         freq_full = traj[1, end]
#         dominant = abs(freq_full - 0.5) < 0.001 ? "neither dominant" : (freq_full > 0.5 ? "full" : "partial")
#         fittest = c < 0.2 ? "full" : "partial"
#         push!(phase_rows, (c = c, k = k, freq_full = freq_full, dominant = dominant, fittest = fittest, match = dominant == fittest))
#     end
# end
# df_phase = DataFrame(phase_rows)
# df_phase[!, :match_num] = Float64.(df_phase.match)
# df_phase[!, :alpha] = 0.35 .+ 0.65 .* df_phase.match_num
# @rput df_phase
# R"""
# library(ggplot2)
# c_step <- diff(unique(sort(df_phase$c)))[1]
# band_height <- 0.01
# cols <- c("full" = "#F8766D", "partial" = "#00BFC4", "neither dominant" = "grey55")
# dummy <- data.frame(k = -1, c = -1, dominant = "neither dominant", alpha = 1)
# df_phase_plot <- rbind(df_phase[, c("k", "c", "dominant", "alpha")], dummy)
# k_max <- max(df_phase$k)
# p <- ggplot(df_phase_plot, aes(x = k, y = c)) +
#   geom_tile(aes(fill = dominant, alpha = alpha), width = 1, height = c_step) +
#   annotate("rect", xmin = 0.5, xmax = k_max, ymin = 0, ymax = band_height, fill = "#00BFC4") +
#   annotate("rect", xmin = 0.5, xmax = k_max, ymin = 1 - band_height, ymax = 1, fill = "#F8766D") +
#   guides(fill = guide_legend(override.aes = list(alpha = 1))) +
#   scale_fill_manual(values = cols, name = "Dominant map", na.value = "grey55", drop = FALSE, limits = c("full", "partial", "neither dominant"), labels = c("full" = "Full map", "partial" = "Partial map", "neither dominant" = "Neither dominates")) +
#   scale_alpha_identity() +
#   scale_x_continuous(expand = c(0, 0), breaks = seq(1, k_max, by = 1)) +
#   scale_y_continuous(expand = c(0, 0), limits = c(0, 1)) +
#   coord_cartesian(ylim = c(0, 1), xlim = c(1, k_max)) +
#   labs(x = "k: Number of observed maps", y = "c: Cognitive cost of representing the shortcut", title = "Outcome of cultural evolution as a function of resource constraints",
#   subtitle = "Lighter colors identify parameter values where the suboptimal map dominates") +
#   theme_bw() +
#   theme(panel.grid = element_blank(), legend.position = "right")
# ggsave("plots/2tasks_phase_diagram_c_k.png", plot = p, width = 3.5, height = 2.5, dpi = 300)
# """

# # Categorical phase diagram: k in {1, low, high}, lambda (c) in {minimal, low, moderate, maximal}
# lambda_levels = ["minimal", "low", "moderate", "maximal"]
# k_levels = ["1", "low", "high"]
# fill_rules = Dict(
#     ("minimal", "1") => "grey", ("minimal", "low") => "red", ("minimal", "high") => "red",
#     ("maximal", "1") => "grey", ("maximal", "low") => "teal", ("maximal", "high") => "teal",
#     ("low", "1") => "grey", ("moderate", "1") => "grey",
#     ("low", "low") => "light_teal", ("low", "high") => "dark_red",
#     ("moderate", "low") => "dark_teal", ("moderate", "high") => "light_red",
# )
# cat_rows = [(lambda = lambda, k = k, fill_cat = get(fill_rules, (lambda, k), "grey")) for lambda in lambda_levels for k in k_levels]
# df_cat = DataFrame(cat_rows)
# @rput df_cat
# R"""
# library(ggplot2)
# df_cat$lambda <- factor(df_cat$lambda, levels = c("minimal", "low", "moderate", "maximal"))
# df_cat$k <- factor(df_cat$k, levels = c("1", "low", "high"))
# fill_cols <- c("red" = "#F8766D", "teal" = "#00BFC4", "grey" = "grey55",
#   "light_teal" = "#7DDFE0", "dark_teal" = "#00BFC4", "light_red" = "#FBB0A8", "dark_red" = "#F8766D")
# p_cat <- ggplot(df_cat, aes(x = k, y = lambda)) +
#   geom_tile(aes(fill = fill_cat), width = 0.9, height = 0.9) +
#   scale_fill_manual(values = fill_cols, name = "Dominant map", na.value = "grey70",
#     breaks = c("red", "teal", "grey"),
#     labels = c("red" = "Full map", "teal" = "Partial map", "grey" = "Neither dominates")) +
#   scale_x_discrete(expand = c(0, 0)) +
#   scale_y_discrete(expand = c(0, 0)) +
#   labs(x = "k: Number of observed maps", y = expression(lambda*": Cognitive cost"), title = "Cultural evolutionary equilibria",
#   subtitle = "Lighter shades: suboptimal map dominates") +
#   theme_bw() +
#   theme(panel.grid = element_blank(), legend.position = "right")
# ggsave("plots/2tasks_phase_diagram_categorical.png", plot = p_cat, width = 6, height = 5, dpi = 150)
# """

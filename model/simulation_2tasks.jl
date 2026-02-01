using Distributed
nprocs() == 1 && addprocs()
@everywhere begin
    include("evolution.jl")
    using DataFrames
    using StatsBase
end

using RCall

# %% --------

# Selection is "best of k" over (construal, task) draws. Full beats partial only on the rare task (task 2): fitness (full, task2) = -1-c > -2 = (partial, *). That outcome has prob ≈ freq_full * 0.2 (only 10% when freq is uniform). So with small k we rarely see it; the max in the sample is usually -2 (partial), so partial is selected more often until k is large enough that at least one (full, task2) draw is likely. Hence full can have higher expected fitness (c < 0.2) but still lose at equilibrium when k < 7.

const CONSTRUAL_NAMES_2 = ["full", "partial"]

task_prob = [0.9, 0.1]
action_utility = [
    -2.0 -1.0
    -2.0 -2.0
]
representation_cost = [1.0, 0.0]
n_construals = 2
num_tasks = 2
mutation = uniform_mutation(n_construals, 0.05)

k = 3
λ = 0.15
σ = 0.01
m = ConstrualTaskModel(task_prob, num_tasks, action_utility, representation_cost, λ, k, :poisson, σ, mutation, 10)
evolve(m, ones(n_construals) / n_construals)
#df_traj = DataFrame(traj)

# Fixation (fixed-point freq of "full") as function of k, lambda, num_tasks; fixed σ
σ_fixed = 0.01
n_gen = 100
lambda_vals = collect(0.0:0.05:1.0)
k_vals = collect(1:10)
num_tasks_vals = [1, 2, 3, 4, 5, 6, 7, 8]
freq_uniform = ones(n_construals) / n_construals

# %% --------

params = grid(
    σ_fitness = [0.01, .05, .25],
    lambda = 0.0:0.1:1.0,
    k = 1:10,
    num_tasks = [1, 2, 4, 8],
)

df_full = dataframe(params, parallel=true) do prm
    m_pt = ConstrualTaskModel(; # NOTE the ;
        task_prob,
        prm.num_tasks,
        action_utility,
        representation_cost,
        λ=prm.lambda,
        k=float(prm.k),
        max_type=:poisson,
        prm.σ_fitness,
        mutation,
        n_generations=100,
    )
    traj_pt = evolve(m_pt, freq_uniform)
    freq_full = traj_pt[1, end]
    dominant = freq_full > 0.5 ? "full" : (freq_full < 0.5 ? "partial" : "neither")
    (;freq_full, dominant, trajectory=traj_pt[1, :])
end
df_fixation = select(trajectories, Not(:trajectory))


# %% --------

task_prob_str = "[" * join(round.(task_prob; digits=2), ", ") * "]"
sigma_fixed = σ_fixed

@rput df_fixation k_vals sigma_fixed n_gen task_prob_str

R"""
library(ggplot2)
p <- ggplot(df_fixation, aes(x = k, y = lambda, fill = freq_full)) +
  geom_raster() +
  scale_fill_viridis_c(option = "plasma", limits = c(0, 1), name = "freq(full)\nat fixation") +
  facet_grid(σ_fitness ~ num_tasks, labeller=label_both) +
  labs(x = "k (expected number observed)", y = expression(lambda),
    title = paste0("Freq(full) at gen ", n_gen),
    subtitle = paste0("Task probs = ", task_prob_str)) +
  scale_x_continuous(breaks = k_vals) +
  coord_cartesian(xlim=c(NULL), ylim=c(0, 0.5)) +
  geom_hline(yintercept=.1, color="white", linetype="dashed") + # CHECK THIS: threshold for optimal?
  theme_minimal()
ggsave("plots/2tasks_fixation_k_lambda_num_tasks.png", plot = p, width = 8, height = 5, dpi = 150)
"""

# %% --------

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

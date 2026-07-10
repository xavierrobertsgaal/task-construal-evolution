using Distributed
using RCall
using JLD2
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
const P_TASK_LABEL = RUN_ID == "advantage" ? "Pr(swimmer)" : "Pr(afraid of heights)"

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
    task_probs = [[0.0, 1.0], [0.05, 0.95], [0.1, 0.9], [0.15, 0.85], [0.2, 0.8], [0.25, 0.75], [0.3, 0.7], [0.35, 0.65], [0.4, 0.6], [0.45, 0.55], [0.5, 0.5], [0.55, 0.45], [0.6, 0.4], [0.65, 0.35], [0.7, 0.3], [0.75, 0.25], [0.8, 0.2], [0.85, 0.15], [0.9, 0.1], [0.95, 0.05], [1.0, 0.0]],
    num_tasks = 1,
    λ = collect(0.0:0.05:1.00),
    k = collect(0.1:0.05:10)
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

# save the dataframe to a JLD2 file and the fixation dataframe to a .csv
jldsave("$(data_prefix).jld2"; df_full)
df_fixation = select(df_full, Not(:trajectory))

# %% --------

# Prepare parameters for R plotting - look at five values of task_probs for the same lambda and k, only plot the p(include shortcut)

lambda = 0.5
k = 4
task_prob_vals = [0.1, 0.3, 0.5, 0.7, 0.9]
sub = filter(row -> row.λ == lambda && row.k == k && row.task_probs[2] in task_prob_vals, df_full)
df_plot = DataFrame([(lambda = row.λ, k = row.k, task2_prob = row.task_probs[2], generation = gen - 1, frequency = row.trajectory[gen]) 
    for row in eachrow(sub) if row.construal == "full" for gen in 1:length(row.trajectory)])
label_term = LABEL_TERM
p_task_label = P_TASK_LABEL
@rput df_plot lambda k RUN_ID label_term p_task_label
R"""
library(ggplot2)
ggplot(df_plot, aes(x = generation, y = frequency, color = as.factor(task2_prob))) +
  geom_line(linewidth = 0.8) +
  labs(x = "Generation", y = paste0("Pr(Include ", label_term, ") in population"), title = paste0(label_term, ": Equilibrium as ", p_task_label, " varies")) +
  coord_cartesian(xlim = c(0, 15)) +
  scale_color_viridis_d(option = "cividis", name = p_task_label) +
  theme_bw()
ggsave(paste0("plots/2tasks_evolution_trajectory_lambda_",lambda,"_k_",k,"_vary_task_prob_", RUN_ID, ".png"), width = 4.5, height = 3, dpi = 300)
"""

# %% --------

# Now look at five values of lambda for the same k and task_prob; only plot p(include shortcut)
lambda_vals = [0.1, 0.3, 0.5, 0.7, 0.9]
k = 4
task_prob = RUN_ID == "advantage" ? [0.8, 0.2] : [0.1, 0.9]
sub = filter(row -> row.k == k && row.task_probs == task_prob && row.λ in lambda_vals, df_full)
df_plot = DataFrame([(lambda = row.λ, k = row.k, task2_prob = row.task_probs[2], generation = gen - 1, frequency = row.trajectory[gen])
    for row in eachrow(sub) if row.construal == "full" for gen in 1:length(row.trajectory)])
@rput df_plot k task_prob lambda_vals RUN_ID label_term
R"""
library(ggplot2)
ggplot(df_plot, aes(x = generation, y = frequency, color = as.factor(lambda))) +
  geom_line(linewidth = 0.8) +
  labs(x = "Generation", y = paste0("Pr(Include ", label_term, ") in population"), title = paste0(label_term, ": Equilibrium as cognitive cost varies")) +
  coord_cartesian(xlim = c(0, 15)) +
  scale_color_viridis_d(option = "cividis", name = "Cognitive cost") +
  theme_bw()
ggsave(paste0("plots/2tasks_evolution_trajectory_task_prob_g2_", task_prob[2], "_k_", k, "_vary_lambda_", RUN_ID, ".png"), width = 4.5, height = 3, dpi = 300)
"""


# %% --------

fill_high = RUN_ID == "disadvantage" ? "#31A354" : "red"
abline_color = RUN_ID == "disadvantage" ? "black" : "black"

# Heatmap: p(include shortcut) vs. lambda and rare_task_prob (aggregate over k)
df_heat = filter(row -> row.construal == "full", df_fixation)
df_heat = select(df_heat, :λ, :task_probs, :freq_end)
df_heat.freq_full = df_heat.freq_end
df_heat.rare_task_prob = getindex.(df_heat.task_probs, 2)
df_heat.lambda = df_heat.λ
df_heat = combine(groupby(select(df_heat, :lambda, :rare_task_prob, :freq_full), [:lambda, :rare_task_prob]), :freq_full => mean => :freq_full)
p_task_label = P_TASK_LABEL
@rput df_heat RUN_ID label_term fill_high p_task_label abline_color
R"""
library(ggplot2)
p <- ggplot(df_heat, aes(x = lambda, y = rare_task_prob, fill = freq_full)) +
  geom_tile() +
  geom_abline(slope = 1, intercept = 0, linetype = "dashed", color = abline_color) +
  scale_fill_gradient(low = "white", high = fill_high, limits = c(0, 1), name = paste0("Pr(Include ", label_term, ")")) +
  scale_y_continuous(limits = c(0, 1), breaks = c(0, 0.25, 0.5, 0.75, 1)) +
  scale_x_continuous(limits = c(0, 1), breaks = seq(0.0, 1.0, by = 0.25)) +
  labs(x = "Cognitive cost", y = p_task_label, title = paste0("Pr(Include ", label_term, ") at equilibrium")) +
  theme_bw()
ggsave(paste0("plots/2tasks_heatmap_p_shortcut_lambda_rare_prob_", RUN_ID, ".png"), p, width = 4.5, height = 3, dpi = 300)
"""

# %% --------

# # Heatmap: outcome (P(include)) vs k and VOR differential, faceted by λ (model: λ = cost, k = interaction rate).
# # VOR = utility − cost; vor_differential = rare_task_prob - λ. Selection driven mainly by k in moderate VOR ranges.
# df_heat = filter(row -> row.construal == "full", df_fixation)
# df_heat = select(df_heat, :λ, :k, :num_tasks, :task_probs, :freq_end)
# df_heat.freq_full = df_heat.freq_end
# df_heat.vor_differential = getindex.(df_heat.task_probs, 2) .* df_heat.num_tasks .- df_heat.λ
# lambda_facet = [0.1, 0.3, 0.5, 0.7, 0.9]
# df_heat = filter(row -> row.λ in lambda_facet, df_heat)
# df_heat.lambda = df_heat.λ
# df_heat = select(df_heat, :lambda, :k, :vor_differential, :freq_full)
# @rput df_heat RUN_ID label_term fill_high
# R"""
# library(ggplot2)
# dir.create("plots", showWarnings = FALSE)
# p <- ggplot(df_heat, aes(x = k, y = vor_differential, fill = freq_full)) +
#   geom_tile() +
#   facet_wrap(~ lambda, labeller = labeller(lambda = function(x) paste0("Cognitive cost = ", x))) +
#   scale_fill_gradient(low = "white", high = fill_high, limits = c(0, 1), name = paste0("Pr(Include ", label_term, ")")) +
#   geom_hline(yintercept = 0, linetype = "dashed", color = "white") +
#   labs(x = "Social interaction rate", y = paste0("VOR(", label_term, ") - VOR(No ", label_term, ")"),
#        title = paste0("Pr(Include ", label_term, ") at equilibrium (by cognitive cost)")) +
#   scale_x_continuous(breaks = seq(1, 10, by = 1)) +
#   theme_bw()
# ggsave(paste0("plots/2tasks_heatmap_p_include_shortcut_k_utility_", RUN_ID, ".png"), p, width = 10, height = 6, dpi = 300)
# """

# Heatmap: task_prob fixed at 0.5. So VOR diff varies as a function of lambda
df_heat_taskprob = filter(row -> row.construal == "full" && row.task_probs == [0.5, 0.5], df_fixation)
df_heat_taskprob = select(df_heat_taskprob, :k, :λ, :freq_end)
df_heat_taskprob.freq_full = df_heat_taskprob.freq_end
df_heat_taskprob.vor_differential = 0.5 .- df_heat_taskprob.λ
df_heat_taskprob = select(df_heat_taskprob, :k, :vor_differential, :freq_full)
@rput df_heat_taskprob RUN_ID label_term fill_high abline_color
R"""
p05 <- ggplot(df_heat_taskprob, aes(x = k, y = vor_differential, fill = freq_full)) +
  geom_tile() +
  scale_fill_gradient(low = "white", high = fill_high, limits = c(0, 1), name = paste0("Pr(Include ", label_term, ")")) +
  scale_y_continuous(limits = c(-0.5, 0.5)) +
  geom_hline(yintercept = 0, linetype = "dashed", color = abline_color) +
  labs(x = "Social interaction rate", y = paste0("VOR(", label_term, ") - VOR(No ", label_term, ")"),
       title = paste0("Pr(Include ", label_term, ") at equilibrium (Pr(swimmer) = 0.5)")) +
  scale_x_continuous(breaks = seq(1, 10, by = 1)) +
  theme_bw()
ggsave(paste0("plots/2tasks_heatmap_p_include_shortcut_k_utility_taskprob0.5_", RUN_ID, ".png"), p05, width = 5, height = 3.5, dpi = 300)
"""


# Heatmap: lambda fixed at 0.5. At fixed lambda, VOR diff = Pr(b) - lambda, so y is just P(b) (rare task prob). But let's actually scale it by that number.
df_heat_05 = filter(row -> row.construal == "full" && row.λ == 0.5, df_fixation)
df_heat_05 = select(df_heat_05, :k, :task_probs, :freq_end)
df_heat_05.freq_full = df_heat_05.freq_end
df_heat_05.rare_task_prob = getindex.(df_heat_05.task_probs, 2)
df_heat_05.vor_differential = df_heat_05.rare_task_prob .- 0.5
df_heat_05 = select(df_heat_05, :k, :vor_differential, :freq_full)
@rput df_heat_05 RUN_ID label_term fill_high abline_color
R"""
library(ggplot2)
p05 <- ggplot(df_heat_05, aes(x = k, y = vor_differential, fill = freq_full)) +
  geom_tile() +
  scale_fill_gradient(low = "white", high = fill_high, limits = c(0, 1), name = paste0("Pr(Include ", label_term, ")")) +
  scale_y_continuous(limits = c(-0.5, 0.5)) +
  geom_hline(yintercept = 0, linetype = "dashed", color = abline_color) +
  labs(x = "Social interaction rate", y = paste0("VOR(", label_term, ") - VOR(No ", label_term, ")"),
       title = paste0("Pr(Include ", label_term, ") at equilibrium (cognitive cost = 0.5)")) +
  scale_x_continuous(breaks = seq(1, 10, by = 1)) +
  theme_bw()
ggsave(paste0("plots/2tasks_heatmap_p_include_shortcut_k_utility_lambda0.5_", RUN_ID, ".png"), p05, width = 5, height = 3.5, dpi = 300)
"""

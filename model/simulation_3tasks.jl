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
end

const CONSTRUAL_NAMES = ["both", "shortcut_only", "insurance_only", "neither"]

### MODEL AS APPLIED TO THREE TASK GRAPH ### 


action_utility = [
    -2 -1 -2
    -2 -1 -3
    -2 -2 -2
    -2 -2 -3
]
representation_cost = [2, 1, 1, 0]
n_construals = length(representation_cost)
freq_uniform = ones(n_construals) / n_construals
mutation = uniform_mutation(n_construals, 0.05)
n_gens = 100
task_prob_vals = [[.6, .2, .2], [.7, .15, .15], [.8, .1, .1], [.9, .05, .05]]
λ_vals = collect(0.0:0.05:1.0)
σ_vals = sort([collect(0.01:0.02:0.25); 0.1])
k_vals = collect(1:10)
num_tasks_vals = collect(1:8)

params = [merge(p, (; task_probs=tp)) for p in grid(
    λ = λ_vals,
    σ = σ_vals,
    k = k_vals,
    num_tasks = num_tasks_vals,
) for tp in task_prob_vals]

# @ FRED: RENAME df_full TO df_full_3tasks!

df_full = DataFrame()
if isfile("df_full_3tasks.jld2")
    df_full = load("df_full_3tasks.jld2")["df_full"]
    params_already_run = unique(select(df_full, [:λ, :σ, :k, :num_tasks, :task_probs]))
    params_to_run = antijoin(DataFrame(params), params_already_run, on=[:λ, :σ, :k, :num_tasks, :task_probs])
    params = [ (; row...) for row in eachrow(params_to_run) ]
end

println("Running $(length(params)) simulations")

if !isempty(params)
    df_new = dataframe(params, parallel=true) do param
    m = ConstrualTaskModel(param.task_probs, param.num_tasks, action_utility, representation_cost, param.λ, param.k, :poisson, param.σ, mutation, n_gens)
    traj = evolve(m, freq_uniform)
    freqs_end = traj[:, end]
    dominant = (maximum(freqs_end) - minimum(freqs_end) <= 0.05) ? "none_dominate" : CONSTRUAL_NAMES[argmax(freqs_end)]
    map(1:n_construals) do i
        (; construal = CONSTRUAL_NAMES[i], trajectory = traj[i, :], freq_end = traj[i, end], dominant)
    end
end
    df_full = nrow(df_full) > 0 ? vcat(df_full, df_new) : df_new
end
df_fixation = select(df_full, Not(:trajectory))

# serialize df_full to a JLD2 file
jldsave("df_full_3tasks.jld2"; df_full)

# save df_fixation to a .csv
CSV.write("df_fixation_3tasks.csv", df_fixation)

# confirm that all trajectories do not change by more than 0.05 in the last 10 generations
@assert all([abs(t[lastindex(t)-10] - t[lastindex(t)]) < 0.05 for t in df_full.trajectory]) "At least one trajectory did not converge"

# Plot one trajectory as a function of generation for a given lambda, k, and task_probs
sub_sigma = 0.1
sub_num_tasks = 1
sub_task_probs = [.6, .2, .2]
sub_k = 10
sub_lambda = 0.1
sub_idx = (df_full.σ .== sub_sigma) .&
          (df_full.num_tasks .== sub_num_tasks) .&
          (map(t -> t == sub_task_probs, df_full.task_probs)) .&
          (df_full.k .== sub_k) .&
          (df_full.λ .== sub_lambda)

one_traj = df_full[sub_idx, [:λ, :k, :construal, :trajectory]]
traj_rows = [ (lambda = row.λ, k = row.k, construal = row.construal, generation = gen - 1, frequency = row.trajectory[gen]) for row in eachrow(one_traj) for gen in 1:length(row.trajectory) ]
df_traj = DataFrame(traj_rows)
subtitle_str = "σ = $(sub_sigma), num_tasks = $(sub_num_tasks), task_probs = [$(join(sub_task_probs, ", "))], k = $(sub_k), ψ = $(sub_lambda)"
fname_traj = "plots/3tasks_evolution_trajectory_lambda_$(sub_lambda)_k_$(sub_k)_task_probs_$(join(sub_task_probs, "_")).png"
@rput df_traj subtitle_str fname_traj
R"""
library(ggplot2)
dir.create("plots", showWarnings = FALSE)
p <- ggplot(df_traj, aes(x = generation, y = frequency, color = construal)) +
  geom_line(linewidth = 0.8) +
  labs(x = "Generation", y = "Frequency", title = "Evolution trajectory") +
  #, subtitle = subtitle_str) +
  coord_cartesian(xlim = c(0, 25)) +
  scale_color_manual(values = c("both" = "#E41A1C", "shortcut_only" = "#377EB8", "insurance_only" = "#4DAF4A", "neither" = "#984EA3"), name = "Construal") +
  theme_bw()
ggsave(fname_traj, p, width = 4.5, height = 3, dpi = 150)
"""

# Plot five trajectory from df_full with sigma = 0.1, num_tasks = 1, task_probs = [0.6, 0.2, 0.2], k = 7, as you vary lambda from 0.1 to 0.9
sub_sigma = 0.1
sub_num_tasks = 1
sub_task_probs = [.6, .2, .2]
sub_k = 7
sub_lambda_vals = collect(0.1:0.1:0.9)
sub_idx = (df_full.σ .== sub_sigma) .&
          (df_full.num_tasks .== sub_num_tasks) .&
          (map(t -> t == sub_task_probs, df_full.task_probs)) .&
          (df_full.k .== sub_k) .&
          in.(df_full.λ, Ref(sub_lambda_vals))

one_traj = df_full[sub_idx, [:λ, :k, :construal, :trajectory]]
traj_rows = [ (lambda = row.λ, k = row.k, construal = row.construal, generation = gen - 1, frequency = row.trajectory[gen]) for row in eachrow(one_traj) for gen in 1:length(row.trajectory) ]
df_traj = DataFrame(traj_rows)
subtitle_str = "σ = $(sub_sigma), num_tasks = $(sub_num_tasks), task_probs = [$(join(sub_task_probs, ", "))], k = $(sub_k), ψ ∈ [$(first(sub_lambda_vals)), $(last(sub_lambda_vals))]"

# P(include shortcut) and P(include insurance) separately, one line per λ
df_traj_shortcut = combine(groupby(df_traj, [:lambda, :k, :generation])) do g
    (; frequency = sum(g.frequency[in.(g.construal, Ref(["both", "shortcut_only"]))]))
end
df_traj_insurance = combine(groupby(df_traj, [:lambda, :k, :generation])) do g
    (; frequency = sum(g.frequency[in.(g.construal, Ref(["both", "insurance_only"]))]))
end
@rput df_traj_shortcut df_traj_insurance subtitle_str
R"""
library(ggplot2)
dir.create("plots", showWarnings = FALSE)
p_shortcut <- ggplot(df_traj_shortcut, aes(x = generation, y = frequency, color = as.factor(lambda))) +
  geom_line(linewidth = 0.8) +
  labs(x = "Generation", y = "P(Include shortcut) in population", title = "P(Include shortcut) as ψ varies") +
  coord_cartesian(xlim = c(0, 25)) +
  scale_color_viridis_d(option = "plasma", name = "ψ") +
  theme_bw()
ggsave("plots/3tasks_evolution_p_shortcut_vary_lambda.png", p_shortcut, width = 4.5, height = 3, dpi = 150)

p_insurance <- ggplot(df_traj_insurance, aes(x = generation, y = frequency, color = as.factor(lambda))) +
  geom_line(linewidth = 0.8) +
  labs(x = "Generation", y = "P(Include insurance) in population", title = "P(Include insurance) as ψ varies") +
  coord_cartesian(xlim = c(0, 25)) +
  scale_color_viridis_d(option = "plasma", name = "ψ") +
  theme_bw()
ggsave("plots/3tasks_evolution_p_insurance_vary_lambda.png", p_insurance, width = 4.5, height = 3, dpi = 150)
"""

# Heatmaps: P(include shortcut) and P(include insurance) and P(include both) at equilibrium, as function of ψ and probability of rare goal
fix_shortcut = combine(groupby(df_fixation, [:λ, :σ, :k, :num_tasks, :task_probs])) do g
    (; p_shortcut = sum(g.freq_end[in.(g.construal, Ref(["both", "shortcut_only"]))]))
end
fix_insurance = combine(groupby(df_fixation, [:λ, :σ, :k, :num_tasks, :task_probs])) do g
    (; p_insurance = sum(g.freq_end[in.(g.construal, Ref(["both", "insurance_only"]))]))
end
fix_both = combine(groupby(df_fixation, [:λ, :σ, :k, :num_tasks, :task_probs])) do g
    (; p_both = sum(g.freq_end[in.(g.construal, Ref(["both"]))]))
end
heat_sigma = 0.1
heat_k = 7
heat_num_tasks = 1
df_heat_shortcut = filter(row -> row.σ == heat_sigma && row.k == heat_k && row.num_tasks == heat_num_tasks, fix_shortcut)
df_heat_shortcut.rare_task_prob = getindex.(df_heat_shortcut.task_probs, 2)
df_heat_shortcut.lambda = df_heat_shortcut.λ
df_heat_shortcut = select(df_heat_shortcut, :lambda, :rare_task_prob, :p_shortcut)
df_heat_insurance = filter(row -> row.σ == heat_sigma && row.k == heat_k && row.num_tasks == heat_num_tasks, fix_insurance)
df_heat_insurance.rare_task_prob = getindex.(df_heat_insurance.task_probs, 2)
df_heat_insurance.lambda = df_heat_insurance.λ
df_heat_insurance = select(df_heat_insurance, :lambda, :rare_task_prob, :p_insurance)
@rput df_heat_shortcut df_heat_insurance
R"""
library(ggplot2)
dir.create("plots", showWarnings = FALSE)
p_shortcut <- ggplot(df_heat_shortcut, aes(x = lambda, y = as.factor(rare_task_prob), fill = p_shortcut)) +
  geom_tile() +
  scale_fill_gradient(low = "white", high = "red", limits = c(0, 1), name = "P(Include shortcut)") +
  labs(x = "ψ", y = "Probability of rare goal", title = "P(Include shortcut) at equilibrium") +
  theme_bw()
ggsave("plots/3tasks_heatmap_p_shortcut_lambda_rare_prob.png", p_shortcut, width = 4.5, height = 3, dpi = 150)

p_insurance <- ggplot(df_heat_insurance, aes(x = lambda, y = as.factor(rare_task_prob), fill = p_insurance)) +
  geom_tile() +
  scale_fill_gradient(low = "white", high = "green", limits = c(0, 1), name = "P(Include insurance)") +
  labs(x = "ψ", y = "Probability of rare goal", title = "P(Include insurance) at equilibrium") +
  theme_bw()
ggsave("plots/3tasks_heatmap_p_insurance_lambda_rare_prob.png", p_insurance, width = 4.5, height = 3, dpi = 150)
"""

# P(include both)
df_heat_both = filter(row -> row.σ == heat_sigma && row.k == heat_k && row.num_tasks == heat_num_tasks, fix_both)
df_heat_both.rare_task_prob = getindex.(df_heat_both.task_probs, 2)
df_heat_both.lambda = df_heat_both.λ
df_heat_both = select(df_heat_both, :lambda, :rare_task_prob, :p_both)
@rput df_heat_both
R"""
library(ggplot2)
dir.create("plots", showWarnings = FALSE)
p_both <- ggplot(df_heat_both, aes(x = lambda, y = as.factor(rare_task_prob), fill = p_both)) +
  geom_tile() +
  scale_fill_gradient(low = "white", high = "blue", limits = c(0, 1), name = "P(Include both)") +
  labs(x = "ψ", y = "Probability of rare goal", title = "P(Include both) at equilibrium") +
  theme_bw()
ggsave("plots/3tasks_heatmap_p_both_lambda_rare_prob.png", p_both, width = 4.5, height = 3, dpi = 150)
"""

# Heatmaps: P(include shortcut) and P(include insurance) vs k (x, labeled λ) and VOR (utility − cost), plasma fill, white breakeven line
df_heat_vor_shortcut = filter(row -> row.σ == heat_sigma, fix_shortcut)
df_heat_vor_shortcut.utility = getindex.(df_heat_vor_shortcut.task_probs, 2) .* df_heat_vor_shortcut.num_tasks .- df_heat_vor_shortcut.λ
df_heat_vor_shortcut = select(df_heat_vor_shortcut, :k, :utility, :p_shortcut)
df_heat_vor_insurance = filter(row -> row.σ == heat_sigma, fix_insurance)
df_heat_vor_insurance.utility = getindex.(df_heat_vor_insurance.task_probs, 2) .* df_heat_vor_insurance.num_tasks .- df_heat_vor_insurance.λ
df_heat_vor_insurance = select(df_heat_vor_insurance, :k, :utility, :p_insurance)
@rput df_heat_vor_shortcut df_heat_vor_insurance
R"""
library(ggplot2)
dir.create("plots", showWarnings = FALSE)
p_vor_shortcut <- ggplot(df_heat_vor_shortcut, aes(x = k, y = utility, fill = p_shortcut)) +
  geom_tile() +
  scale_fill_viridis_c(option = "plasma", limits = c(0, 1), name = "P(Include shortcut)") +
  geom_hline(yintercept = 0, linetype = "dashed", color = "white") +
  labs(x = "λ", y = "VOR(Full) - VOR(Partial)", title = "P(Include shortcut) at equilibrium") +
  theme_bw()
ggsave("plots/3tasks_heatmap_p_shortcut_k_utility.png", p_vor_shortcut, width = 7.5, height = 3.75, dpi = 150)

p_vor_insurance <- ggplot(df_heat_vor_insurance, aes(x = k, y = utility, fill = p_insurance)) +
  geom_tile() +
  scale_fill_viridis_c(option = "plasma", limits = c(0, 1), name = "P(Include insurance)") +
  geom_hline(yintercept = 0, linetype = "dashed", color = "white") +
  labs(x = "λ", y = "VOR(Full) - VOR(Partial)", title = "P(Include insurance) at equilibrium") +
  theme_bw()
ggsave("plots/3tasks_heatmap_p_insurance_k_utility.png", p_vor_insurance, width = 7.5, height = 3.75, dpi = 150)
"""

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
  labs(x = "Generation", y = "P(Include shortcut) in population", title = "P(Include shortcut) as ψ varies", subtitle = subtitle_str) +
  coord_cartesian(xlim = c(0, 25)) +
  scale_color_viridis_d(option = "plasma", name = "ψ") +
  theme_bw()
ggsave("plots/3tasks_evolution_p_shortcut_vary_lambda.png", p_shortcut, width = 6, height = 4, dpi = 150)

p_insurance <- ggplot(df_traj_insurance, aes(x = generation, y = frequency, color = as.factor(lambda))) +
  geom_line(linewidth = 0.8) +
  labs(x = "Generation", y = "P(Include insurance) in population", title = "P(Include insurance) as ψ varies", subtitle = subtitle_str) +
  coord_cartesian(xlim = c(0, 25)) +
  scale_color_viridis_d(option = "plasma", name = "ψ") +
  theme_bw()
ggsave("plots/3tasks_evolution_p_insurance_vary_lambda.png", p_insurance, width = 6, height = 4, dpi = 150)
"""

# Now one for p(include shortcut)



# # Evolution trajectory from df_full: subset then unnest trajectory
# sub_traj = df_full[
#     (df_full.σ .== σ_vals[1]) .&
#     (df_full.num_tasks .== num_tasks_vals[1]) .&
#     map(t -> t == task_prob_vals[1], df_full.task_probs),
#     [:λ, :k, :construal, :trajectory]
# ]
# traj_rows = [ (lambda = row.λ, k = row.k, construal = row.construal, generation = gen - 1, frequency = row.trajectory[gen]) for row in eachrow(sub_traj) for gen in 1:length(row.trajectory) ]
# df_traj = DataFrame(traj_rows)
# @rput df_traj
# R"""
# dir.create("plots", showWarnings = FALSE)
# library(ggplot2)
# ggplot(df_traj, aes(x = generation, y = frequency, color = construal)) +
#   geom_line(linewidth = 0.8) +
#   facet_grid(k ~ lambda, labeller = label_both) +
#   labs(x = "generation", y = "frequency", title = "Evolution trajectory (subset: sigma[1], num_tasks[1], task_probs[1])") +
#   theme_bw() +
#   coord_cartesian(xlim = c(0, max(df_traj$generation)))
# ggsave("plots/3tasks_evolution_trajectory.png", width = 14, height = 10, dpi = 150)
# """

# # Phase diagram from df_fixation: unstack construal -> freq_end, add dominance
# df_dominant_construal = combine(groupby(df_full, [:λ, :σ, :k, :num_tasks, :task_probs]), :dominant => first => :dominant_construal)
# df_phase = unstack(df_fixation, :construal, :freq_end)
# df_phase.dominance = max.(df_phase.both, df_phase.shortcut_only, df_phase.insurance_only, df_phase.neither)
# λ_max = maximum(df_phase.λ)
# slopes = -representation_cost
# boundary_rows = []
# for (tp_idx, tp) in enumerate(task_prob_vals)
#     intercepts = action_utility * tp
#     for i in 1:n_construals, j in (i+1):n_construals
#         denom = slopes[j] - slopes[i]
#         abs(denom) < 1e-12 && continue
#         c_bound = (intercepts[i] - intercepts[j]) / denom
#         (c_bound <= 0 || c_bound >= λ_max) && continue
#         push!(boundary_rows, (task_probs_id = tp_idx, c = c_bound, label = CONSTRUAL_NAMES[i] * " = " * CONSTRUAL_NAMES[j]))
#     end
# end
# df_boundaries = isempty(boundary_rows) ? DataFrame(task_probs_id = Int[], c = Float64[], label = String[]) : combine(groupby(DataFrame(boundary_rows), [:task_probs_id, :c]), :label => (l -> join(l, " / ")) => :label)
# df_phase.task_probs_id = [findfirst(isequal(tp), task_prob_vals) for tp in df_phase.task_probs]
# λ_u = sort(unique(df_phase.λ))
# k_u = sort(unique(df_phase.k))
# lambda_step = length(λ_u) > 1 ? minimum(diff(λ_u)) : 0.05
# k_step = length(k_u) > 1 ? minimum(diff(k_u)) : 1
# df_phase_r = rename(df_phase, :λ => :lambda)
# @rput df_phase_r df_boundaries lambda_step k_step
# R"""
# library(ggplot2)
# cols <- c("both" = "#E41A1C", "shortcut_only" = "#377EB8", "insurance_only" = "#4DAF4A", "neither" = "#984EA3", "none_dominate" = "grey55")
# p <- ggplot(df_phase_r, aes(x = k, y = lambda)) +
#   geom_tile(aes(fill = dominant, alpha = dominance), width = k_step, height = lambda_step) +
#   geom_hline(data = df_boundaries, aes(yintercept = c), linewidth = 0.6, color = "grey30", linetype = "longdash") +
#   facet_wrap(~ task_probs_id, labeller = labeller(task_probs_id = function(x) paste("task_probs", x))) +
#   scale_fill_manual(values = cols, name = "dominant construal", na.value = "grey70") +
#   scale_alpha_continuous(range = c(0.18, 1), name = "dominance\nadvantage", labels = scales::percent) +
#   scale_x_continuous(expand = c(0, 0)) +
#   scale_y_continuous(expand = c(0, 0)) +
#   labs(x = "k", y = "lambda", title = "Phase diagram (from df_full)", subtitle = "Darkness = equilibrium share of dominant; hlines = E[fitness] boundaries per task_probs") +
#   theme_bw(base_size = 11) +
#   theme(panel.grid = element_blank(), legend.position = "right", plot.subtitle = element_text(color = "grey40"))
# ggsave("plots/3tasks_phase_diagram.png", plot = p, width = 9, height = 6, dpi = 150)
# """

# # Simplex phase portrait: use first param from df_full
# first_param = (λ = df_full.λ[1], σ = df_full.σ[1], k = df_full.k[1], num_tasks = df_full.num_tasks[1], task_probs = df_full.task_probs[1])
# model_simplex = ConstrualTaskModel(first_param.task_probs, first_param.num_tasks, action_utility, representation_cost, first_param.λ, first_param.k, :poisson, first_param.σ, mutation, 200)
# step = 0.04
# arrow_scale = 0.08
# vector_field = []
# for f1 in 0:step:1
#     for f2 in 0:step:(1 - f1 + 1e-10)
#         f3 = 1 - f1 - f2
#         f3 < -1e-10 && continue
#         f3 = max(0.0, f3)
#         freq = [f1, f2, f3, 1.0 - f1 - f2 - f3]
#         any(freq .< -1e-10) && continue
#         freq .= max.(0.0, freq)
#         freq ./= sum(freq)
#         next = phi(model_simplex, freq)
#         x, y = barycentric_to_cartesian(freq[1], freq[2], freq[3])
#         x_next, y_next = barycentric_to_cartesian(next[1], next[2], next[3])
#         push!(vector_field, (x = x, y = y, xend = x + arrow_scale * (x_next - x), yend = y + arrow_scale * (y_next - y)))
#     end
# end
# traj_matrix = reduce(hcat, df_full.trajectory[1:n_construals])
# traj_simplex = [ (generation = g - 1, x = barycentric_to_cartesian(traj_matrix[1, g], traj_matrix[2, g], traj_matrix[3, g])[1], y = barycentric_to_cartesian(traj_matrix[1, g], traj_matrix[2, g], traj_matrix[3, g])[2]) for g in 1:size(traj_matrix, 2) ]
# fp = find_fixed_point(model_simplex, freq_uniform)
# fp_x, fp_y = barycentric_to_cartesian(fp[1], fp[2], fp[3])
# tri_vertices = [ (x = 0.0, y = 0.0), (x = 1.0, y = 0.0), (x = 0.5, y = sqrt(3) / 2), (x = 0.0, y = 0.0) ]
# df_tri_labels = DataFrame(label = ["both", "shortcut_only", "insurance_only"], x = [0.0, 1.0, 0.5], y = [-0.08, -0.08, sqrt(3) / 2 + 0.08])
# df_vec = DataFrame(vector_field)
# df_traj_simplex = DataFrame(traj_simplex)
# df_tri = DataFrame(tri_vertices)
# λ_simplex = first_param.λ
# k_simplex = first_param.k
# @rput df_vec df_traj_simplex df_tri df_tri_labels fp_x fp_y λ_simplex k_simplex
# R"""
# library(ggplot2)
# p <- ggplot() +
#   geom_path(data = df_tri, aes(x = x, y = y), linewidth = 0.5, colour = "gray50") +
#   geom_text(data = df_tri_labels, aes(x = x, y = y, label = label), size = 3) +
#   geom_segment(data = df_vec, aes(x = x, y = y, xend = xend, yend = yend),
#                arrow = arrow(length = unit(0.04, "inches")), linewidth = 0.15, colour = "gray35", alpha = 0.7) +
#   geom_path(data = df_traj_simplex, aes(x = x, y = y), linewidth = 0.9, colour = "darkblue") +
#   annotate("point", x = fp_x, y = fp_y, size = 4, colour = "black", fill = "yellow", pch = 21) +
#   coord_fixed() +
#   labs(x = "", y = "", title = paste0("Simplex dynamics (λ = ", λ_simplex, ", k = ", k_simplex, ") from df_full")) +
#   theme_bw() +
#   theme(panel.grid = element_blank(), axis.ticks = element_blank(), axis.text = element_blank())
# ggsave("plots/3tasks_simplex_phase_portrait.png", p, width = 7, height = 6, dpi = 150)
# """


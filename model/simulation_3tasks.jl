include("evolution.jl")
include("utils.jl")
using RCall
using DataFrames

const CONSTRUAL_NAMES = ["both", "shortcut_only", "insurance_only", "neither"]

### MODEL AS APPLIED TO THREE TASK GRAPH ### 

task_prob = [.7, .15, .15]
action_utility = [
    -2 -1 -2
    -2 -1 -3
    -2 -2 -2
    -2 -2 -3
]
representation_cost = [2, 1, 1, 0]
n_construals = 4
mutation = uniform_mutation(n_construals, 0.05)

const c_max_3tasks = 1.0
c_vals = collect(0.0:0.05:c_max_3tasks)
k_vals = collect(1:10)
freq_uniform = ones(4) / 4
# Different starting points to check frequency-dependence
freq0_starts = [
    #("uniform", freq_uniform),
    ("all_both", [1.0, 0.0, 0.0, 0.0]),
    #("all_shortcut", [0.0, 1.0, 0.0, 0.0]),
    #("all_insurance", [0.0, 0.0, 1.0, 0.0]),
    ("all_neither", [0.0, 0.0, 0.0, 1.0]),
]
probs_grid = []
fitness_grid = []
traj_grid = []
for c in c_vals
    for k in k_vals
        m = ConstrualTaskModel(task_prob, action_utility, representation_cost, c, k, mutation, 100)
        fitness_mat = compute_fitness(m)
        expected_fitness = fitness_mat * task_prob
        p = selection_probabilities(m, freq_uniform)
        for (i, name) in enumerate(CONSTRUAL_NAMES)
            push!(fitness_grid, (c = Float64(c), k = k, construal = name, fitness = expected_fitness[i]))
            push!(probs_grid, (c = Float64(c), k = k, construal = name, probability = p[i]))
        end
        for (start_name, freq0) in freq0_starts
            traj = evolve(m, freq0)
            for (i, name) in enumerate(CONSTRUAL_NAMES)
                for gen in 0:size(traj, 2) - 1
                    push!(traj_grid, (c = Float64(c), k = k, start = start_name, construal = name, generation = gen, frequency = traj[i, gen + 1]))
                end
            end
        end
    end
end

# Verify final-generation frequencies are approximately equal across starting points (for each c, k, construal)
df_traj = DataFrame(traj_grid)
last_gen = maximum(df_traj.generation)
df_last = df_traj[df_traj.generation .== last_gen, :]
for sub in groupby(df_last, [:c, :k, :construal])
    freqs = sub.frequency
    #@assert all(isapprox.(freqs, freqs[1]; atol=1e-5)) "final freq differs across starts for (c=$(sub.c[1]), k=$(sub.k[1]), $(sub.construal[1]))"
end

# Plot expected fitness for each construal vs c (fitness does not depend on k)
df_fitness = DataFrame(fitness_grid)
@rput df_fitness
R"""
library(ggplot2)
ggplot(df_fitness, aes(x = c, y = fitness, color = construal)) +
  geom_line(linewidth = 1) +
  labs(x = "c", y = "expected fitness", title = "Expected fitness vs c") +
  theme_bw()
ggsave("plots/expected_fitness_c.png", width = 10, height = 8, dpi = 150)
"""

# Plot selection probabilities in the first generation for each construal vs c and k
df_probs = DataFrame(probs_grid)
@rput df_probs
R"""
library(ggplot2)
ggplot(df_probs, aes(x = c, y = probability, color = construal)) +
  geom_line(linewidth = 1) +
  facet_wrap(~ k, labeller = label_both) +
  labs(x = "c", y = "probability", title = "First generation selection probabilities vs c and k") +
  theme_bw()
ggsave("plots/selection_probabilities_c_k.png", width = 10, height = 8, dpi = 150)
"""

# Plot evolution trajectory: frequency vs generation, one panel per (c, k), linetype = starting point
@rput df_traj
R"""
library(ggplot2)
ggplot(df_traj, aes(x = generation, y = frequency, color = construal, linetype = start)) +
  geom_line(linewidth = 0.8) +
  facet_grid(k ~ c, labeller = label_both) +
  labs(x = "generation", y = "frequency", title = "Evolution trajectory by starting point") +
  theme_bw() +
  coord_cartesian(xlim = c(0, 100))
ggsave("plots/evolution_trajectory_c_k.png", width = 14, height = 10, dpi = 150)
"""

# Phase diagram: fill = dominant construal; lines = E[fitness] boundaries
intercepts = action_utility * task_prob
slopes = -representation_cost
boundary_rows = []
for i in 1:n_construals, j in (i+1):n_construals
    denom = slopes[j] - slopes[i]
    abs(denom) < 1e-12 && continue
    c_bound = (intercepts[i] - intercepts[j]) / denom
    (c_bound <= 0 || c_bound >= c_max_3tasks) && continue
    push!(boundary_rows, (c = c_bound, label = CONSTRUAL_NAMES[i] * " = " * CONSTRUAL_NAMES[j]))
end
if isempty(boundary_rows)
    df_boundaries = DataFrame(c = Float64[], label = String[])
else
    df_b = DataFrame(boundary_rows)
    df_boundaries = combine(groupby(df_b, :c), :label => (l -> join(l, " / ")) => :label)
end

c_phase = collect(0.0:0.02:c_max_3tasks)
k_phase = collect(1:10)
phase_rows = []
for c in c_phase
    for k in k_phase
        m = ConstrualTaskModel(task_prob, action_utility, representation_cost, Float64(c), k, mutation, 100)
        traj = evolve(m, freq_uniform)
        freqs = traj[:, end]
        dom_idx = argmax(freqs)
        push!(phase_rows, (c = c, k = k, both = freqs[1], shortcut_only = freqs[2], insurance_only = freqs[3], neither = freqs[4], dominant = CONSTRUAL_NAMES[dom_idx], dominance = freqs[dom_idx]))
    end
end
df_phase = DataFrame(phase_rows)
@rput df_phase
@rput df_boundaries
R"""
library(ggplot2)
c_phase <- unique(sort(df_phase$c))
k_phase <- unique(sort(df_phase$k))
c_step <- if (length(c_phase) > 1) min(diff(c_phase)) else 0.02
k_step <- if (length(k_phase) > 1) min(diff(k_phase)) else 1
cols <- c("both" = "#E41A1C", "shortcut_only" = "#377EB8", "insurance_only" = "#4DAF4A", "neither" = "#984EA3")
construal_levels <- c("both", "shortcut_only", "insurance_only", "neither")
df_phase$dominant <- factor(df_phase$dominant, levels = construal_levels)
dummy_tiles <- data.frame(c = -0.5, k = -0.5, dominant = factor(construal_levels, levels = construal_levels), dominance = 1, both = 0.25, shortcut_only = 0.25, insurance_only = 0.25, neither = 0.25)
df_phase_plot <- rbind(df_phase, dummy_tiles)
k_max <- max(df_phase$k)
k_min <- min(df_phase$k)
k_breaks <- seq(floor(k_min), ceiling(k_max), by = 1)
p <- ggplot(df_phase_plot, aes(x = k, y = c)) +
  geom_tile(aes(fill = dominant, alpha = dominance), width = k_step, height = c_step) +
  geom_hline(data = df_boundaries, aes(yintercept = c), linewidth = 0.6, color = "grey30", linetype = "longdash") +
  scale_fill_manual(values = cols, name = "dominant construal", na.value = "grey70", drop = FALSE, limits = construal_levels) +
  scale_alpha_continuous(range = c(0.18, 1), limits = c(0.25, 1), breaks = c(0.25, 0.5, 0.75, 1), name = "dominance\nadvantage", labels = scales::percent) +
  scale_x_continuous(expand = c(0, 0), breaks = k_breaks, labels = as.character(k_breaks)) +
  scale_y_continuous(expand = c(0, 0)) +
  coord_cartesian(xlim = c(k_min, k_max), ylim = c(min(c_phase), max(c_phase))) +
  guides(fill = guide_legend(override.aes = list(alpha = 1))) +
  labs(x = "k", y = "c", title = "Phase diagram", subtitle = "Darkness = equilibrium share of dominant") +
  theme_bw(base_size = 11) +
  theme(panel.grid = element_blank(), legend.position = "right", plot.subtitle = element_text(color = "grey40"))
ggsave("plots/3tasks_phase_diagram_c_k.png", plot = p, width = 9, height = 6, dpi = 150)
"""

# =============================================================================
# Simplex phase portrait: triangle (f1, f2, f3), f4 = 1 - f1 - f2 - f3
# =============================================================================
# Build phase portrait and trajectories for one (c, k)
c_simplex = 0.2
k_simplex = 10
model_simplex = ConstrualTaskModel(task_prob, action_utility, representation_cost, c_simplex, k_simplex, mutation, 200)

# Grid in simplex (f1, f2, f3): fine and dense so flow direction is clear near the fixed point
step = 0.04
arrow_scale = 0.08
vector_field = []
for f1 in 0:step:1
    for f2 in 0:step:(1 - f1 + 1e-10)
        f3 = 1 - f1 - f2
        f3 < -1e-10 && continue
        f3 = max(0.0, f3)
        freq = [f1, f2, f3, 1.0 - f1 - f2 - f3]
        any(freq .< -1e-10) && continue
        freq .= max.(0.0, freq)
        freq ./= sum(freq)
        next = phi(model_simplex, freq)
        x, y = barycentric_to_cartesian(freq[1], freq[2], freq[3])
        x_next, y_next = barycentric_to_cartesian(next[1], next[2], next[3])
        push!(vector_field, (x = x, y = y, xend = x + arrow_scale * (x_next - x), yend = y + arrow_scale * (y_next - y)))
    end
end

# Trajectories from each start
traj_simplex = []
for (start_name, freq0) in freq0_starts
    path = evolve(model_simplex, freq0)
    for gen in axes(path, 2)
        f1, f2, f3 = path[1, gen], path[2, gen], path[3, gen]
        x, y = barycentric_to_cartesian(f1, f2, f3)
        push!(traj_simplex, (start = start_name, generation = gen - 1, x = x, y = y))
    end
end

# Fixed point
fp = find_fixed_point(model_simplex, freq_uniform)
fp_x, fp_y = barycentric_to_cartesian(fp[1], fp[2], fp[3])

# Triangle vertices for outline (f1=1, f2=1, f3=1 at the three vertices)
tri_vertices = [
    (x = 0.0, y = 0.0),
    (x = 1.0, y = 0.0),
    (x = 0.5, y = sqrt(3) / 2),
    (x = 0.0, y = 0.0),
]
df_tri_labels = DataFrame(
    label = ["both", "shortcut_only", "insurance_only"],
    x = [0.0, 1.0, 0.5],
    y = [-0.08, -0.08, sqrt(3) / 2 + 0.08],
)

df_vec = DataFrame(vector_field)
df_traj_simplex = DataFrame(traj_simplex)
df_tri = DataFrame(tri_vertices)
@rput df_vec df_traj_simplex df_tri df_tri_labels fp_x fp_y c_simplex k_simplex
R"""
library(ggplot2)
# Triangle outline
p <- ggplot() +
  geom_path(data = df_tri, aes(x = x, y = y), linewidth = 0.5, colour = "gray50") +
  geom_text(data = df_tri_labels, aes(x = x, y = y, label = label), size = 3) +
  geom_segment(data = df_vec, aes(x = x, y = y, xend = xend, yend = yend),
               arrow = arrow(length = unit(0.04, "inches")), linewidth = 0.15, colour = "gray35", alpha = 0.7) +
  geom_path(data = df_traj_simplex, aes(x = x, y = y, colour = start), linewidth = 0.9) +
  annotate("point", x = fp_x, y = fp_y, size = 4, colour = "black", fill = "yellow", pch = 21) +
  coord_fixed() +
  labs(x = "", y = "", title = paste0("Simplex dynamics (c = ", c_simplex, ", k = ", k_simplex, ")")) +
  theme_bw() +
  theme(panel.grid = element_blank(), axis.ticks = element_blank(), axis.text = element_blank())
ggsave("plots/simplex_phase_portrait.png", p, width = 7, height = 6, dpi = 150)
"""


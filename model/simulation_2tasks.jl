include("evolution.jl")
using DataFrames

# Selection is "best of k" over (construal, task) draws. Full beats partial only on the rare task (task 2): fitness (full, task2) = -1-c > -2 = (partial, *). That outcome has prob ≈ freq_full * 0.2 (only 10% when freq is uniform). So with small k we rarely see it; the max in the sample is usually -2 (partial), so partial is selected more often until k is large enough that at least one (full, task2) draw is likely. Hence full can have higher expected fitness (c < 0.2) but still lose at equilibrium when k < 7.

const CONSTRUAL_NAMES_2 = ["full", "partial"]

task_prob = [0.8, 0.2]
action_utility = [
    -2.0 -1.0
    -2.0 -2.0
]
representation_cost = [1.0, 0.0]
n_construals = 2
mutation = uniform_mutation(n_construals, 0.05)

c_vals = [0.1, 0.2, 0.3, 0.4]
k_vals = [1, 2, 3, 5, 7, 9]
freq_uniform = ones(n_construals) / n_construals

probs_grid = []
fitness_grid = []
traj_grid = []
for c in c_vals
    for k in k_vals
        m = ConstrualTaskModel(task_prob, action_utility, representation_cost, c, k, mutation, 1000)
        fitness_mat = compute_fitness(m)
        expected_fitness = fitness_mat * task_prob
        p = selection_probabilities(m, freq_uniform)
        for (i, name) in enumerate(CONSTRUAL_NAMES_2)
            push!(fitness_grid, (c = Float64(c), k = k, construal = name, fitness = expected_fitness[i]))
            push!(probs_grid, (c = Float64(c), k = k, construal = name, probability = p[i]))
        end
            traj = evolve(m, freq_uniform)
        for (i, name) in enumerate(CONSTRUAL_NAMES_2)
            for gen in 0:size(traj, 2) - 1
                push!(traj_grid, (c = Float64(c), k = k, construal = name, generation = gen, frequency = traj[i, gen + 1]))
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
    @assert all(isapprox.(freqs, freqs[1]; atol=1e-5)) "final freq differs across starts for (c=$(sub.c[1]), k=$(sub.k[1]), $(sub.construal[1]))"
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
ggsave("plots/2tasks_expected_fitness_c.png", width = 10, height = 8, dpi = 150)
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
ggsave("plots/2tasks_selection_probabilities_c_k.png", width = 10, height = 8, dpi = 150)
"""

# Plot evolution trajectory: frequency vs generation, one panel per (c, k), linetype = starting point
@rput df_traj
R"""
library(ggplot2)
ggplot(df_traj, aes(x = generation, y = frequency, color = construal)) +
  geom_line(linewidth = 0.8) +
  facet_grid(k ~ c, labeller = label_both) +
  labs(x = "generation", y = "frequency", title = "Evolution trajectory") +
  theme_bw() +
  coord_cartesian(xlim = c(0, 100))
ggsave("plots/2tasks_evolution_trajectory_c_k.png", width = 14, height = 10, dpi = 150)
"""

include("max_k.jl")
using LinearAlgebra
using RCall
using DataFrames

const CONSTRUAL_NAMES = ["both", "shortcut_only", "insurance_only", "neither"]

struct ConstrualTaskModel
    task_prob::Vector{Float64}
    action_utility::Matrix{Float64}       # n_construals × n_tasks
    representation_cost::Vector{Float64}   # length n_construals
    c::Float64
    k::Int                                 # number observed ("best of k")
    mutation::Matrix{Float64}              # n_construals × n_construals (from → to)
    n_generations::Int                      # number of generations to run
end

function compute_fitness(m::ConstrualTaskModel)
    m.action_utility .- (m.c .* m.representation_cost)
end

function selection_probabilities(model::ConstrualTaskModel, freq::Vector{Float64})
    fitness = compute_fitness(model)
    task_prob = model.task_prob
    probs = (freq * task_prob')
    p_max_k = max_k_dist(vec(fitness), vec(probs), model.k)
    P = reshape(p_max_k, size(fitness))
    dropdims(sum(P; dims = 2), dims = 2)
end

# Mutation: diagonal = 1 - rate (stay same), off-diagonals = rate/(n-1) (mutate uniformly to another).
function uniform_mutation(n::Int, rate::Float64)
    # Stay probability (minus the transition to self) times identity matrix plus mutate probability times ones matrix
    (1 - rate - rate / (n - 1)) * Matrix(I, n, n) + (rate / (n - 1)) * ones(n, n)
end

function evolution_step(model::ConstrualTaskModel, selection_probs::Vector{Float64})
    # Can also be written using matrix multiplication:
    # new = model.mutation * selection_probs
    idx = eachindex(selection_probs)
    new = map(idx) do to
        sum(idx) do from
            selection_probs[from] * model.mutation[from, to]
        end
    end
    new ./ sum(new)
end

function evolve(model::ConstrualTaskModel, freq0::Vector{Float64})
    n = length(freq0)
    traj = zeros(n, model.n_generations + 1)
    traj[:, 1] = freq0
    freq = copy(freq0)
    for t in 1:model.n_generations
        sel = selection_probabilities(model, freq)
        freq = evolution_step(model, sel)
        traj[:, t + 1] = freq
    end
    traj
end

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

c_vals = [0, 0.25, 0.5, 0.75, 1, 2]
k_vals = [1, 3, 10, 30]
freq_uniform = ones(4) / 4
# Different starting points to check frequency-dependence
freq0_starts = [
    ("uniform", freq_uniform),
    ("all_both", [1.0, 0.0, 0.0, 0.0]),
    ("all_shortcut", [0.0, 1.0, 0.0, 0.0]),
    ("all_insurance", [0.0, 0.0, 1.0, 0.0]),
    ("all_neither", [0.0, 0.0, 0.0, 1.0]),
]
probs_grid = []
fitness_grid = []
traj_grid = []
for c in c_vals
    for k in k_vals
        m = ConstrualTaskModel(task_prob, action_utility, representation_cost, c, k, mutation, 1000)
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



### OLD SANITY CHECK: 3 CONSTRUALS, 2 TASKS (FOR COMPARISON) ### 
task_prob_sanity_check = [.2, .8]
fitness_sanity_check = [
    5 5  # normal
    9 4  # advantage rare task
    1 6  # disadvantage rare task
]

@assert (fitness_sanity_check * task_prob_sanity_check) ≈ [5, 5, 5]  # all the same in expectation

function selection_probabilities_sanity_check(task_prob, fitness, k, freq)
    probs = (freq * task_prob')
    p_max_k = max_k_dist(vec(fitness), vec(probs), k)
    P = reshape(p_max_k, size(fitness))
    dropdims(sum(P; dims = 2), dims = 2)
end

probs_sanity_check = [selection_probabilities_sanity_check(task_prob_sanity_check, fitness_sanity_check, k, ones(3) / 3) for k in 1:30]
probs_matrix_sanity_check = reduce(hcat, probs_sanity_check)'
k_sanity_check = 1:30
@rput k_sanity_check probs_matrix_sanity_check
R"""
library(ggplot2)
library(tidyr)
df <- data.frame(k = k_sanity_check, normal = probs_matrix_sanity_check[, 1], advantage_rare = probs_matrix_sanity_check[, 2], disadvantage_rare = probs_matrix_sanity_check[, 3])
df_long <- pivot_longer(df, -k, names_to = "construal", values_to = "probability")
ggplot(df_long, aes(x = k, y = probability, color = construal)) +
  geom_line(linewidth = 1) +
  labs(x = "k", y = "probability", title = "Selection Probabilities (2 tasks)") +
  theme_bw()
ggsave("plots/selection_probabilities_sanity_check.png", width = 8, height = 6, dpi = 150)
"""
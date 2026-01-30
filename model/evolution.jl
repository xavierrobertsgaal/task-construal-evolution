include("max_k.jl")
using LinearAlgebra

export ConstrualTaskModel, compute_fitness, selection_probabilities,
       uniform_mutation, evolution_step, evolve, phi, find_fixed_point

# -----------------------------------------------------------------------------
# Model
# -----------------------------------------------------------------------------
struct ConstrualTaskModel
    task_prob::Vector{Float64}
    action_utility::Matrix{Float64}       # n_construals × n_tasks
    representation_cost::Vector{Float64}   # length n_construals
    c::Float64
    k::Int                                 # number observed ("best of k")
    mutation::Matrix{Float64}              # n_construals × n_construals (from → to)
    n_generations::Int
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

# -----------------------------------------------------------------------------
# Mutation and evolution
# -----------------------------------------------------------------------------
function uniform_mutation(n::Int, rate::Float64)
    (1 - rate - rate / (n - 1)) * Matrix(I, n, n) + (rate / (n - 1)) * ones(n, n)
end

function evolution_step(model::ConstrualTaskModel, selection_probs::Vector{Float64})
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

function phi(model::ConstrualTaskModel, freq::Vector{Float64})
    sel = selection_probabilities(model, freq)
    evolution_step(model, sel)
end

function find_fixed_point(model::ConstrualTaskModel, freq0::Vector{Float64}; tol = 1e-10, maxiter = 5000)
    freq = copy(freq0)
    for _ in 1:maxiter
        next = phi(model, freq)
        if maximum(abs.(next .- freq)) < tol
            return next
        end
        freq = next
    end
    freq
end

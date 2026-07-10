include("max_k.jl")
include("max_poisson.jl")
using LinearAlgebra
using Combinatorics
using Distributions

export ConstrualTaskModel, compute_fitness, selection_probabilities,
       uniform_mutation, evolution_step, evolve, phi, find_fixed_point

# -----------------------------------------------------------------------------
# Model
# -----------------------------------------------------------------------------
@kwdef struct ConstrualTaskModel
    task_prob::Vector{Float64}
    num_tasks::Int # number of tasks each agent is assigned (drawn iid from task_prob)
    action_utility::Matrix{Float64} # n_construals × n_tasks
    representation_cost::Vector{Float64} # length n_construals
    λ::Float64 # scales representation cost
    k::Union{Int,Float64} # number observed (Int for discrete, Float64 expected count for poisson)
    max_type::Symbol # :discrete or :poisson
    σ_fitness::Union{Float64,Nothing} # required when max_type == :poisson (fitness noise scale)
    mutation::Matrix{Float64} # n_construals × n_construals (from → to)
    n_generations::Int
end

# Calculate probability with multinomial coefficient
# What's the probability that my set of tasks is composed of x1 tasks of type 1, x2 tasks of type 2, etc.?
function prob_task_combination(combination, probs)
    counts = [count(==(i), combination) for i in eachindex(probs)]
    multinomial_coef = factorial(length(combination)) / prod(factorial(k) for k in counts)
    prob_product = prod(probs[i]^counts[i] for i in eachindex(probs))
    return multinomial_coef * prob_product
end


function compute_fitness(m::ConstrualTaskModel, construal, task)
    m.action_utility[construal,task] - (m.λ * m.representation_cost[construal])
end

function selection_probabilities(model::ConstrualTaskModel, freq::Vector{Float64})
    # get all the task combinations
    combs = collect(with_replacement_combinations(eachindex(model.task_prob), model.num_tasks))
    # find the probability of each task combination
    assignment_prob = [prob_task_combination(c, model.task_prob) for c in combs]
    # multiply the assignment probability by the freq
    probs = (freq * assignment_prob')
    # find the average fitness over the tasks in each assigned task combination
    construals = eachindex(freq)
    fitness = map(Iterators.product(construals, combs)) do (construal, task_combination)
        mean(compute_fitness(model, construal, task) for task in task_combination)
    end
    fvec = vec(fitness)
    pvec = vec(probs)
    # find the max-k dist over the assignment fitness
    if model.max_type == :poisson
        @assert model.σ_fitness !== nothing "σ_fitness required when max_type == :poisson"
        K = Float64(model.k)
        dists = Normal.(fvec, model.σ_fitness)
        p_max_k = max_k_dist_poisson(dists, pvec, K)
    else
        p_max_k = max_k_dist(fvec, pvec, Int(model.k))
    end
    # reshape the probabilities back into the original shape
    P = reshape(p_max_k, size(fitness))
    # sum the probabilities over the construals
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

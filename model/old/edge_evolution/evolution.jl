"""
LEGACY: Full Enumeration Evolution Model
========================================

WARNING: This file contains the OLD approach that enumerates all 2^n construals.
For large graphs, use the mean-field approach in:
  - inference.jl (approximation methods)
  - transmission.jl (cultural transmission models)  
  - simulation.jl (main simulation script)

This file is kept for backwards compatibility with:
  - tests.jl
  - simulation_simple.jl
"""

##### IMPORTS #####
using Graphs         # For graph operations, SimpleDiGraph
using LinearAlgebra  # For dot product
using Statistics     # For mean
using Random         # For shuffle!
using Dates          # For now() in logging
import Graphs: nv    # extending Graphs.nv to work on EvolutionaryModel

##### TYPE DEFINITIONS #####
# Main model struct
struct EvolutionaryModel
    n_edge::Int
    full_graph::SimpleDiGraph{Int}
    full_edges::Vector{Edge{Int}}
    graph_transition_matrix::Matrix{Float64}
    construals::Vector{BitVector}
    tasks::Vector{Tuple{Int, Int}}
    task_probs::Vector{Float64}
    fitness::Vector{Float64}
    mutation_rate::Float64
end

##### FITNESS FUNCTIONS #####

# Fitness function type and callable structs
abstract type FitnessFunction end

struct RolloutFitness <: FitnessFunction
    max_depth::Int
end

# Compute fitness for a single construal
function (f::RolloutFitness)(construal::BitVector, graph::AbstractGraph, edges::Vector{<:Edge}, tasks::Vector{<:Tuple{Int, Int}}, task_probs::Vector{Float64})
    # Get transition matrix for this construal's subgraph
    subg = subgraph(construal, nv(graph), edges)
    T = compute_transition_matrix(subg)
    
    # Calculate max_depth'th power of T to get probabilities of reaching each node in exactly max_depth steps
    T_final = T^f.max_depth
    
    # For each task, look up probability of reaching goal from start in exactly max_depth steps
    mean(zip(tasks, task_probs)) do ((start, goal), prob)
        T_final[start, goal] * prob
    end
end

struct MemoryFitness <: FitnessFunction
    rate::Float64
end

function (f::MemoryFitness)(construal::BitVector)
    exp(-f.rate * sum(construal))
end

function (f::MemoryFitness)(construal::BitVector, full_graph::AbstractGraph, edges::Vector{<:Edge}, tasks::Vector{<:Tuple{Int, Int}}, task_probs::Vector{Float64})
    f(construal) # Delegates to the single argument version to preserve compatibility in create_model
end

"""
BoundedPlanningFitness - Fitness function modeling a computationally-bounded agent.

Key insight: An unbounded agent always benefits from more edges (better navigation).
A bounded agent has a FIXED computational budget that gets spread thinner with more edges.

Parameters:
- total_rollout_budget: FIXED total rollouts per decision (divided among options)
- max_steps: Maximum steps before giving up  
- edge_costs: Dict mapping Edge -> cost

The bounded computation works as:
- At each decision point, agent has `total_rollout_budget` rollouts to allocate
- With k options, each gets `total_rollout_budget ÷ k` rollouts
- More edges → more options → fewer rollouts per option → noisier estimates → worse decisions

This creates a NATURAL trade-off without explicit penalty:
- More edges → can potentially find shorter paths (if estimates were perfect)
- More edges → noisier value estimates → more suboptimal choices
"""
struct BoundedPlanningFitness <: FitnessFunction
    total_rollout_budget::Int  # Fixed budget divided among options
    max_steps::Int
    edge_costs::Dict{Edge{Int}, Int}
    scale::Float64
end

BoundedPlanningFitness(budget::Int, max_steps::Int, edge_costs::Dict{Edge{Int}, Int}) =
    BoundedPlanningFitness(budget, max_steps, edge_costs, 100.0)

"""
BoundedSearchFitness - Models bounded rationality via LIMITED SEARCH, not random rollouts.

Key insight: Humans don't plan via random rollouts - they use heuristic search.
With bounded computation:
- Agent uses best-first search on construal to find path to goal
- Search is LIMITED to `max_expansions` node expansions total
- More edges = higher branching factor = budget depleted faster = often incomplete search
- Must act on incomplete information when budget exhausted

This creates a natural trade-off:
- More edges → more options at each node → search budget consumed faster
- More edges → potentially shorter paths IF search completes
- Fewer edges → search more likely to complete → better path quality
"""
struct BoundedSearchFitness <: FitnessFunction
    max_expansions::Int  # Total node expansions allowed per journey
    edge_costs::Dict{Edge{Int}, Int}
    scale::Float64
    noise_std::Float64  # Noise on perceived edge costs (models imperfect knowledge)
    failure_penalty::Float64  # Cost added when path not found
end

BoundedSearchFitness(max_expansions::Int, edge_costs::Dict{Edge{Int}, Int}, scale::Float64) =
    BoundedSearchFitness(max_expansions, edge_costs, scale, 0.0, 200.0)

BoundedSearchFitness(max_expansions::Int, edge_costs::Dict{Edge{Int}, Int}, scale::Float64, noise::Float64) =
    BoundedSearchFitness(max_expansions, edge_costs, scale, noise, 200.0)

"""
Best-first search with bounded node expansions and optional cost noise.
Noise models imperfect planning - more edges = more noisy estimates = more errors.

Returns (path_cost, search_completed) where:
- path_cost: total edge cost of path found (or best estimate + penalty if incomplete)
- search_completed: whether search found goal within budget
"""
function bounded_best_first_search(construal_graph::AbstractGraph, start::Int, goal::Int,
                                    edge_costs::Dict{Edge{Int}, Int}, max_expansions::Int;
                                    noise_std::Float64=0.0)
    if start == goal
        return (0.0, true)
    end
    
    # Priority queue: (estimated_total_cost, actual_cost_so_far, node, path)
    # Using actual cost as priority (Dijkstra-style best-first)
    queue = [(0.0, start)]
    dist = Dict{Int, Float64}(start => 0.0)
    visited = Set{Int}()
    expansions = 0
    
    best_dist_to_any = Inf  # Track closest we got to goal (by hops)
    closest_node_cost = Inf
    
    while !isempty(queue) && expansions < max_expansions
        # Sort by cost (best-first)
        sort!(queue, by=x -> x[1])
        current_cost, current = popfirst!(queue)
        
        current in visited && continue
        push!(visited, current)
        expansions += 1
        
        if current == goal
            return (current_cost, true)
        end
        
        # Expand neighbors
        for neighbor in outneighbors(construal_graph, current)
            neighbor in visited && continue
            
            true_cost = get_edge_cost(edge_costs, current, neighbor)
            # Add noise to perceived cost (models imperfect knowledge)
            perceived_cost = noise_std > 0 ? max(1.0, true_cost + randn() * noise_std) : Float64(true_cost)
            new_cost = current_cost + perceived_cost
            
            if !haskey(dist, neighbor) || new_cost < dist[neighbor]
                dist[neighbor] = new_cost
                push!(queue, (new_cost, neighbor))
            end
        end
    end
    
    # Search didn't complete - return best found path cost + penalty
    # If we got close to goal, that's better than being far
    if haskey(dist, goal)
        return (dist[goal], true)  # Actually found it in the queue
    end
    
    # Return minimum cost found + penalty (incomplete search)
    min_found = isempty(dist) ? 0.0 : minimum(values(dist))
    return (min_found + 500.0, false)  # Large penalty for incomplete
end

"""
Execute a journey using bounded best-first search on construal.
Agent plans on construal but can take opportunistic 1-step shortcuts on full graph.
"""
function execute_journey_bounded_search(construal_graph::AbstractGraph, full_graph::AbstractGraph,
                                         start::Int, goal::Int, edge_costs::Dict{Edge{Int}, Int},
                                         max_expansions::Int; noise_std::Float64=0.0)
    pos = start
    total_cost = 0.0
    max_journey_steps = 50  # Safety limit
    
    for _ in 1:max_journey_steps
        if pos == goal
            return total_cost
        end
        
        # Opportunistic: check for 1-step shortcut in full graph
        if goal in outneighbors(full_graph, pos)
            return total_cost + get_edge_cost(edge_costs, pos, goal)
        end
        
        # Plan using bounded search on construal (with noisy estimates)
        path_cost, completed = bounded_best_first_search(construal_graph, pos, goal, 
                                                          edge_costs, max_expansions; 
                                                          noise_std=noise_std)
        
        if !completed || path_cost > 400
            # Search failed or path too expensive - stuck
            return total_cost + 500.0
        end
        
        # Take best first step from construal
        neighbors = outneighbors(construal_graph, pos)
        if isempty(neighbors)
            return total_cost + 500.0  # Stuck
        end
        
        # Find neighbor with best estimated cost-to-go (noisy)
        best_next = neighbors[1]
        best_value = Inf
        
        for n in neighbors
            move_cost = get_edge_cost(edge_costs, pos, n)
            # Quick check: what's shortest path from n to goal? (with noisy estimates)
            remaining, _ = bounded_best_first_search(construal_graph, n, goal, 
                                                      edge_costs, max_expansions;
                                                      noise_std=noise_std)
            total_value = move_cost + remaining
            if total_value < best_value
                best_value = total_value
                best_next = n
            end
        end
        
        total_cost += get_edge_cost(edge_costs, pos, best_next)
        pos = best_next
    end
    
    return total_cost + 500.0  # Didn't reach goal
end

function (f::BoundedSearchFitness)(construal::BitVector, full_graph::AbstractGraph,
                                    edges::Vector{<:Edge}, tasks::Vector{<:Tuple{Int, Int}},
                                    task_probs::Vector{Float64})
    construal_graph = subgraph(construal, nv(full_graph), edges)
    
    total_fitness = 0.0
    for (task, prob) in zip(tasks, task_probs)
        prob == 0 && continue
        start, goal = task
        
        journey_cost = execute_journey_bounded_search(construal_graph, full_graph,
                                                       start, goal, f.edge_costs, f.max_expansions;
                                                       noise_std=f.noise_std)
        # Fitness = exp(-cost / scale)
        task_fitness = exp(-journey_cost / f.scale)
        total_fitness += task_fitness * prob
    end
    
    return total_fitness
end

# Keep old struct for backward compatibility
struct CostWeightedRolloutFitness <: FitnessFunction
    rollout_budget::Int
    max_steps::Int
    edge_costs::Dict{Edge{Int}, Int}
    planning_weight::Float64
    scale::Float64
end

CostWeightedRolloutFitness(rollout_budget::Int, max_steps::Int, edge_costs::Dict{Edge{Int}, Int}) = 
    CostWeightedRolloutFitness(rollout_budget, max_steps, edge_costs, 0.0, 100.0)

"""
Get the cost of traversing an edge (handles both directions for undirected graphs).
"""
function get_edge_cost(edge_costs::Dict{Edge{Int}, Int}, src::Int, dst::Int)
    e1 = Edge(src, dst)
    e2 = Edge(dst, src)
    if haskey(edge_costs, e1)
        return edge_costs[e1]
    elseif haskey(edge_costs, e2)
        return edge_costs[e2]
    else
        error("No cost found for edge ($src, $dst)")
    end
end

"""
Perform a random rollout on the construal subgraph to estimate value of starting at `current`.
Returns: (reached_goal::Bool, total_cost::Int)
"""
function rollout_on_construal(construal_graph::AbstractGraph, current::Int, goal::Int, 
                               edge_costs::Dict{Edge{Int}, Int}, max_steps::Int)
    total_cost = 0
    pos = current
    
    for _ in 1:max_steps
        if pos == goal
            return (true, total_cost)
        end
        
        neighbors = outneighbors(construal_graph, pos)
        if isempty(neighbors)
            return (false, total_cost)  # Stuck
        end
        
        # Random walk
        next_pos = rand(neighbors)
        total_cost += get_edge_cost(edge_costs, pos, next_pos)
        pos = next_pos
    end
    
    return (pos == goal, total_cost)
end

"""
Estimate value of moving to `next_pos` using rollout simulations on the construal.
Returns expected cost to reach goal (or a large penalty if unreachable).
"""
function estimate_move_value(construal_graph::AbstractGraph, next_pos::Int, goal::Int,
                              edge_costs::Dict{Edge{Int}, Int}, rollout_budget::Int, max_steps::Int)
    successes = 0
    total_cost_on_success = 0
    penalty = max_steps * 100  # Large penalty for not reaching goal
    
    for _ in 1:rollout_budget
        reached, cost = rollout_on_construal(construal_graph, next_pos, goal, edge_costs, max_steps)
        if reached
            successes += 1
            total_cost_on_success += cost
        end
    end
    
    if successes == 0
        return penalty
    else
        return total_cost_on_success / successes
    end
end

"""
Execute a task with BOUNDED planning: can only evaluate a limited number of options.

The key mechanism for bounded rationality:
- Agent has `total_budget` rollouts total per decision
- Can only evaluate `total_budget` options (1 rollout each) OR fewer options more thoroughly
- With more options than budget: must SAMPLE which options to evaluate
- More options → more likely to miss the best option → worse decisions

This creates the desired trade-off:
- Few edges: can evaluate all options → find optimal move
- Many edges: can only sample options → may miss best, pick suboptimal

Returns total journey cost.
"""
function execute_task_bounded(construal_graph::AbstractGraph, full_graph::AbstractGraph,
                               start::Int, goal::Int, edge_costs::Dict{Edge{Int}, Int},
                               total_budget::Int, max_steps::Int)
    pos = start
    journey_cost = 0
    
    for step in 1:max_steps
        if pos == goal
            return journey_cost
        end
        
        # Check for opportunistic 1-step shortcut in full graph
        full_neighbors = outneighbors(full_graph, pos)
        if goal in full_neighbors
            journey_cost += get_edge_cost(edge_costs, pos, goal)
            return journey_cost
        end
        
        # Plan using construal with BOUNDED computation
        construal_neighbors = outneighbors(construal_graph, pos)
        
        if isempty(construal_neighbors)
            return journey_cost + max_steps * 100  # Stuck
        end
        
        n_options = length(construal_neighbors)
        
        if n_options == 1
            # Only one choice - no planning needed
            best_move = construal_neighbors[1]
        else
            # KEY: Can only evaluate `total_budget` options total
            # If more options than budget, must SAMPLE (and might miss the best!)
            
            if n_options <= total_budget
                # Can evaluate all options - allocate rollouts evenly
                rollouts_per_option = total_budget ÷ n_options
                options_to_eval = construal_neighbors
            else
                # TOO MANY OPTIONS - must sample! This is where bounded rationality bites
                # Randomly sample which options to even consider
                options_to_eval = shuffle(construal_neighbors)[1:total_budget]
                rollouts_per_option = 1
            end
            
            # Evaluate the options we're considering
            best_move = options_to_eval[1]
            best_value = Inf
            
            for next_pos in options_to_eval
                move_cost = get_edge_cost(edge_costs, pos, next_pos)
                future_value = estimate_move_value(construal_graph, next_pos, goal,
                                                    edge_costs, rollouts_per_option, max_steps - 1)
                total_value = move_cost + future_value
                
                if total_value < best_value
                    best_value = total_value
                    best_move = next_pos
                end
            end
        end
        
        journey_cost += get_edge_cost(edge_costs, pos, best_move)
        pos = best_move
    end
    
    return journey_cost + max_steps * 100  # Didn't reach goal
end

"""
Execute a task using the construal for planning but the full graph for opportunistic shortcuts.
Returns (journey_cost, planning_cost) where:
- journey_cost: total edge costs incurred
- planning_cost: total number of options considered during planning (branching factor × decisions)
"""
function execute_task_with_opportunism(construal_graph::AbstractGraph, full_graph::AbstractGraph,
                                        start::Int, goal::Int, edge_costs::Dict{Edge{Int}, Int},
                                        rollout_budget::Int, max_steps::Int)
    pos = start
    journey_cost = 0
    planning_cost = 0  # Track how many options we had to evaluate
    
    for step in 1:max_steps
        if pos == goal
            return (journey_cost, planning_cost)
        end
        
        # Check for opportunistic 1-step shortcut in full graph
        full_neighbors = outneighbors(full_graph, pos)
        if goal in full_neighbors
            # Direct path to goal exists in full graph - take it!
            # No planning needed for this step (obvious choice)
            journey_cost += get_edge_cost(edge_costs, pos, goal)
            return (journey_cost, planning_cost)
        end
        
        # Plan using construal: evaluate each move in construal
        construal_neighbors = outneighbors(construal_graph, pos)
        
        if isempty(construal_neighbors)
            # Stuck in construal - return high cost
            return (journey_cost + max_steps * 100, planning_cost)
        end
        
        # Planning cost: number of options × rollouts per option
        # This captures "more edges = more paths to search through"
        n_options = length(construal_neighbors)
        planning_cost += n_options * rollout_budget
        
        # Evaluate each possible move using rollouts
        best_move = construal_neighbors[1]
        best_value = Inf
        
        for next_pos in construal_neighbors
            move_cost = get_edge_cost(edge_costs, pos, next_pos)
            future_value = estimate_move_value(construal_graph, next_pos, goal, 
                                                edge_costs, rollout_budget, max_steps - 1)
            total_value = move_cost + future_value
            
            if total_value < best_value
                best_value = total_value
                best_move = next_pos
            end
        end
        
        # Execute the best move
        journey_cost += get_edge_cost(edge_costs, pos, best_move)
        pos = best_move
    end
    
    # Didn't reach goal in max_steps
    return (journey_cost + max_steps * 100, planning_cost)
end

"""
BoundedPlanningFitness: fitness emerges naturally from bounded computation.
No explicit penalty - the cost of more edges comes from noisier planning.
"""
function (f::BoundedPlanningFitness)(construal::BitVector, full_graph::AbstractGraph, 
                                      edges::Vector{<:Edge}, tasks::Vector{<:Tuple{Int, Int}}, 
                                      task_probs::Vector{Float64})
    construal_graph = subgraph(construal, nv(full_graph), edges; directed=is_directed(full_graph))
    
    total_cost = 0.0
    for (task, prob) in zip(tasks, task_probs)
        if prob > 0
            start, goal = task
            cost = execute_task_bounded(construal_graph, full_graph, start, goal,
                                        f.edge_costs, f.total_rollout_budget, f.max_steps)
            total_cost += cost * prob
        end
    end
    
    return exp(-total_cost / f.scale)
end

function (f::CostWeightedRolloutFitness)(construal::BitVector, full_graph::AbstractGraph, 
                                          edges::Vector{<:Edge}, tasks::Vector{<:Tuple{Int, Int}}, 
                                          task_probs::Vector{Float64})
    # Build construal subgraph (preserve directedness of full graph)
    construal_graph = subgraph(construal, nv(full_graph), edges; directed=is_directed(full_graph))
    
    # Evaluate expected costs across all tasks
    total_journey_cost = 0.0
    total_planning_cost = 0.0
    
    for (task, prob) in zip(tasks, task_probs)
        if prob > 0
            start, goal = task
            journey_cost, planning_cost = execute_task_with_opportunism(
                construal_graph, full_graph, start, goal,
                f.edge_costs, f.rollout_budget, f.max_steps)
            total_journey_cost += journey_cost * prob
            total_planning_cost += planning_cost * prob
        end
    end
    
    # Total cost = journey cost + weighted planning cost
    # Planning cost captures "more edges = more paths to search through"
    total_cost = total_journey_cost + f.planning_weight * total_planning_cost
    
    # Convert cost to fitness (higher is better, so invert)
    return exp(-total_cost / f.scale)
end


##### CORE MODEL FUNCTIONS #####
# Model creation and initialization
function create_model(n_vertex::Int, graph_generator::Function, task_proportion::Float64, fitness_function::FitnessFunction, mutation_rate::Float64, fixed_start::Bool=false)
    # First create the full graph structure that defines all possible edges
    full_graph = graph_generator(n_vertex)
    full_edges = collect(edges(full_graph))
    n_edge = length(full_edges)  # Should be 8 for our tree+2 graph

    # Create the transition matrix of the graph -- the probability of reaching any node from any other node along a random walk
    graph_transition_matrix = compute_transition_matrix(full_graph)
    
    # Start with all construals (2^8 possible construals since we have 8 edges)
    construals = all_bitvectors(n_edge)
    tasks = generate_tasks(full_graph; fixed_start=fixed_start)
    task_probs = make_task_probs(tasks, task_proportion)
    
    # Then compute fitness for each construal
    fitness = map(construals) do construal
        fitness_function(construal, full_graph, full_edges, tasks, task_probs)
    end

    return EvolutionaryModel(n_edge, full_graph, full_edges, graph_transition_matrix, construals, tasks, task_probs, fitness, mutation_rate)
end

function create_model(n_vertex::Int, graph_generator::Function, tasks_included::Vector{<:Tuple{Int, Int}}, fitness_function::FitnessFunction, mutation_rate::Float64, fixed_start::Bool=false)
    full_graph = graph_generator(n_vertex)
    full_edges = collect(edges(full_graph))
    n_edge = length(full_edges)
    graph_transition_matrix = compute_transition_matrix(full_graph)
    construals = all_bitvectors(n_edge)
    tasks = generate_tasks(full_graph; fixed_start=fixed_start)
    task_probs = make_task_probs(tasks, tasks_included)
    fitness = map(construals) do construal
        fitness_function(construal, full_graph, full_edges, tasks, task_probs)
    end
    return EvolutionaryModel(n_edge, full_graph, full_edges, graph_transition_matrix, construals, tasks, task_probs, fitness, mutation_rate)
end

"""
Create model for graphs with edge costs (like ring_with_subgraphs).
Uses a graph generator that returns (graph, edge_costs).
"""
function create_model_with_costs(n_vertex::Int, graph_generator::Function, 
                                  fitness_function::FitnessFunction, mutation_rate::Float64;
                                  exclude_length_one::Bool=true)
    full_graph, edge_costs = graph_generator(n_vertex)
    full_edges = collect(edges(full_graph))
    n_edge = length(full_edges)
    graph_transition_matrix = compute_transition_matrix(full_graph)
    construals = all_bitvectors(n_edge)
    
    # Generate all tasks and filter
    tasks = generate_tasks(full_graph; fixed_start=false)
    
    # Optionally exclude length-1 tasks (directly connected nodes)
    if exclude_length_one
        tasks = filter(tasks) do (start, goal)
            !has_edge(full_graph, start, goal) && !has_edge(full_graph, goal, start)
        end
    end
    
    # Uniform task probabilities
    task_probs = ones(length(tasks)) / length(tasks)
    
    # Compute fitness for each construal
    fitness = map(construals) do construal
        fitness_function(construal, full_graph, full_edges, tasks, task_probs)
    end
    
    return EvolutionaryModel(n_edge, full_graph, full_edges, graph_transition_matrix, 
                             construals, tasks, task_probs, fitness, mutation_rate)
end


function evolution_step(model::EvolutionaryModel, fitness_function::FitnessFunction, old::Vector{Float64})
    new = map(model.construals) do to
        prod(1:length(to)) do edge_idx 
            sum(zip(model.construals, old, model.fitness)) do (from, source_prob, source_fitness)
                mutation_prob = (to[edge_idx] == from[edge_idx]) ? 
                    (1 - model.mutation_rate) : model.mutation_rate
                result = source_prob * source_fitness * mutation_prob
            end
        end
    end

    new ./= sum(new)
    return new
end


##### MEAN-FIELD EVOLUTION FOR LARGE GRAPHS #####
"""
Mean-field approximation for cultural evolution over construals.

Instead of tracking a distribution over 2^n construals, we track the marginal
probability p_e that each edge e is included. The full distribution is approximated
as a product of independent Bernoulli distributions:

    P(construal) ≈ ∏_e [p_e^{c_e} × (1-p_e)^{1-c_e}]

This reduces the state space from 2^n to n parameters.
"""
struct MeanFieldModel
    n_edge::Int
    full_graph::SimpleDiGraph{Int}
    full_edges::Vector{Edge{Int}}
    edge_costs::Dict{Edge{Int}, Int}
    tasks::Vector{Tuple{Int, Int}}
    task_probs::Vector{Float64}
    mutation_rate::Float64
    n_samples::Int  # Monte Carlo samples for fitness estimation
end

"""
Compute shortest path length between two nodes using BFS.
"""
function shortest_path_length(graph::AbstractGraph, start::Int, goal::Int)
    start == goal && return 0
    visited = falses(nv(graph))
    visited[start] = true
    queue = [(start, 0)]
    
    while !isempty(queue)
        node, dist = popfirst!(queue)
        for neighbor in outneighbors(graph, node)
            neighbor == goal && return dist + 1
            if !visited[neighbor]
                visited[neighbor] = true
                push!(queue, (neighbor, dist + 1))
            end
        end
    end
    return typemax(Int)  # No path
end

"""
Create a mean-field model using ferry_network.jl style graph construction.

Parameters:
- min_path_length: Minimum shortest path length for tasks (default 2 = exclude length-1)
  Use higher values (3, 4) for longer journeys where mistakes compound
"""
function create_meanfield_model(n_vertex::Int, line_costs::Vector{Int},
                                 mutation_rate::Float64, n_samples::Int;
                                 min_path_length::Int=2)
    # Build digraph with bidirectional edges (like ferry_network.jl)
    coprimes = [k for k in 1:div(n_vertex, 2) if gcd(n_vertex, k) == 1]
    @assert length(coprimes) >= 3 "Need at least 3 coprimes for n=$n_vertex"
    @assert length(line_costs) == 3 "Need exactly 3 line costs"
    
    full_graph = SimpleDiGraph(n_vertex)
    edge_costs = Dict{Edge{Int}, Int}()
    
    # Create three connected subgraphs using coprimes
    for (line_idx, k) in enumerate(coprimes[1:3])
        cost = line_costs[line_idx]
        for i in 1:n_vertex
            # Forward and backward connections
            j_plus = mod1(i + k, n_vertex)
            j_minus = mod1(i - k, n_vertex)
            
            for j in [j_plus, j_minus]
                e = Edge(i, j)
                if !has_edge(full_graph, e)
                    add_edge!(full_graph, e)
                    edge_costs[e] = cost
                end
            end
        end
    end
    
    full_edges = collect(edges(full_graph))
    n_edge = length(full_edges)
    
    # Generate tasks, filtering by minimum path length
    all_tasks = [(i, j) for i in 1:n_vertex for j in 1:n_vertex if i != j]
    tasks = filter(all_tasks) do (start, goal)
        shortest_path_length(full_graph, start, goal) >= min_path_length
    end
    task_probs = ones(length(tasks)) / length(tasks)
    
    @info "Tasks filtered: $(length(all_tasks)) → $(length(tasks)) (min path length = $min_path_length)"
    
    return MeanFieldModel(n_edge, full_graph, full_edges, edge_costs,
                          tasks, task_probs, mutation_rate, n_samples)
end

"""
Sample a construal from edge probabilities.
"""
function sample_construal(edge_probs::Vector{Float64})
    BitVector(rand(length(edge_probs)) .< edge_probs)
end

"""
Compute fitness for a construal using the model's parameters.
"""
function compute_construal_fitness(model::MeanFieldModel, 
                                    fitness_fn::FitnessFunction,
                                    construal::BitVector)
    fitness_fn(construal, model.full_graph, model.full_edges, model.tasks, model.task_probs)
end

"""
Perform one mean-field evolution step.

The Wright-Fisher update with independent mutation:
    p_e(t+1) = (1-μ) × E[w × c_e] / E[w] + μ × (1 - p_e(t))

where:
- w is fitness
- c_e is 1 if edge e is included, 0 otherwise
- expectations are over construals sampled from current edge_probs
"""
function meanfield_evolution_step(model::MeanFieldModel,
                                   fitness_fn::FitnessFunction,
                                   edge_probs::Vector{Float64})
    μ = model.mutation_rate
    n_samples = model.n_samples
    
    # Sample construals and compute fitness
    construals = [sample_construal(edge_probs) for _ in 1:n_samples]
    fitness_values = [compute_construal_fitness(model, fitness_fn, c) for c in construals]
    
    # Compute expectations via Monte Carlo
    total_fitness = sum(fitness_values)
    if total_fitness ≈ 0
        # If all fitness values are ~0, return uniform
        return fill(0.5, model.n_edge)
    end
    
    # E[w × c_e] for each edge
    weighted_inclusion = zeros(model.n_edge)
    for (c, w) in zip(construals, fitness_values)
        weighted_inclusion .+= w .* c
    end
    
    # Selection term: E[w × c_e] / E[w]
    selection_term = weighted_inclusion ./ total_fitness
    
    # Apply mutation: (1-μ) × selection + μ × (1 - p_e)
    # This represents: stay same with prob (1-μ), flip with prob μ
    new_probs = (1 - μ) .* selection_term .+ μ .* (1 .- edge_probs)
    
    # Clamp to valid probabilities
    clamp!(new_probs, 0.0, 1.0)
    
    return new_probs
end

"""
Run mean-field evolution simulation.

Returns history of edge probabilities over generations.
"""
function simulate_meanfield!(model::MeanFieldModel,
                              fitness_fn::FitnessFunction,
                              n_gen::Int;
                              init_probs::Union{Nothing, Vector{Float64}}=nothing,
                              verbose::Bool=true)
    # Initialize: start with all edges included (p=1)
    edge_probs = isnothing(init_probs) ? ones(model.n_edge) : copy(init_probs)
    
    # History: store edge probabilities at each generation
    history = Vector{Vector{Float64}}()
    push!(history, copy(edge_probs))
    
    if verbose
        avg_prob = mean(edge_probs)
        println("Gen 0: avg_edge_prob=$(round(avg_prob, digits=3)), expected_edges=$(round(sum(edge_probs), digits=1))")
    end
    
    for gen in 1:n_gen
        edge_probs = meanfield_evolution_step(model, fitness_fn, edge_probs)
        push!(history, copy(edge_probs))
        
        if verbose && (gen % 10 == 0 || gen == n_gen)
            avg_prob = mean(edge_probs)
            println("Gen $gen: avg_edge_prob=$(round(avg_prob, digits=3)), expected_edges=$(round(sum(edge_probs), digits=1))")
        end
    end
    
    return edge_probs, history
end

"""
Analyze edge probabilities by line (subgraph).
"""
function analyze_edge_probs_by_line(model::MeanFieldModel, edge_probs::Vector{Float64}, 
                                     line_costs::Vector{Int})
    results = Dict{Int, Vector{Float64}}()
    
    for (i, e) in enumerate(model.full_edges)
        cost = model.edge_costs[e]
        if !haskey(results, cost)
            results[cost] = Float64[]
        end
        push!(results[cost], edge_probs[i])
    end
    
    return results
end

##### SHORTEST PATH ANALYSIS (consolidated from ferry_network.jl) #####
"""
Dijkstra's algorithm to find shortest path cost on a construal subgraph.
Returns (path_length, total_cost, path) or (Inf, Inf, []) if no path.
"""
function dijkstra_shortest_path(model::MeanFieldModel, construal::BitVector, 
                                 start::Int, goal::Int)
    if start == goal
        return (0, 0.0, [start])
    end
    
    # Build adjacency from construal
    n = nv(model.full_graph)
    adjacency = Dict{Int, Vector{Tuple{Int, Int}}}()  # node -> [(neighbor, cost), ...]
    
    for (i, has_edge) in enumerate(construal)
        if has_edge
            e = model.full_edges[i]
            cost = model.edge_costs[e]
            s, d = src(e), dst(e)
            
            if !haskey(adjacency, s)
                adjacency[s] = Tuple{Int, Int}[]
            end
            push!(adjacency[s], (d, cost))
        end
    end
    
    # Dijkstra's
    dist = Dict{Int, Float64}(start => 0.0)
    prev = Dict{Int, Int}()
    visited = Set{Int}()
    queue = [(0.0, start)]
    
    while !isempty(queue)
        sort!(queue, by=x -> x[1])
        current_dist, current = popfirst!(queue)
        
        current in visited && continue
        push!(visited, current)
        
        if current == goal
            # Reconstruct path
            path = [goal]
            node = goal
            while haskey(prev, node)
                node = prev[node]
                pushfirst!(path, node)
            end
            return (length(path) - 1, current_dist, path)
        end
        
        !haskey(adjacency, current) && continue
        
        for (neighbor, edge_cost) in adjacency[current]
            neighbor in visited && continue
            alt = current_dist + edge_cost
            if !haskey(dist, neighbor) || alt < dist[neighbor]
                dist[neighbor] = alt
                prev[neighbor] = current
                push!(queue, (alt, neighbor))
            end
        end
    end
    
    return (Inf, Inf, Int[])
end

"""
Compute expected task cost for a construal using Dijkstra's shortest paths.
"""
function compute_expected_cost(model::MeanFieldModel, construal::BitVector)
    total_cost = 0.0
    n_reachable = 0
    
    for (task, prob) in zip(model.tasks, model.task_probs)
        prob == 0 && continue
        start, goal = task
        _, cost, _ = dijkstra_shortest_path(model, construal, start, goal)
        if isfinite(cost)
            total_cost += cost * prob
            n_reachable += 1
        else
            total_cost += 1000.0 * prob  # Large penalty for unreachable
        end
    end
    
    return total_cost, n_reachable
end

"""
Compare fitness of different construal sizes to verify evolutionary dynamics.
"""
function compare_construal_fitness(model::MeanFieldModel, 
                                    fitness_fn::CostWeightedRolloutFitness;
                                    n_samples::Int=50)
    # Test construals at different density levels
    densities = [0.2, 0.4, 0.6, 0.8, 1.0]
    results = Dict{Float64, Vector{Float64}}()
    
    for density in densities
        fitness_vals = Float64[]
        for _ in 1:n_samples
            construal = BitVector(rand(model.n_edge) .< density)
            f = compute_construal_fitness(model, fitness_fn, construal)
            push!(fitness_vals, f)
        end
        results[density] = fitness_vals
    end
    
    return results
end

##### SIMULATION FUNCTIONS #####
function simulate!(model::EvolutionaryModel, fitness_function::FitnessFunction, population::Vector{Float64}, n_gen::Int, log_level::Symbol=:streamlined)

    # Initialize population array with the first generation equal to the initial population and the rest zeros
    populations = [zeros(length(population)) for _ in 1:n_gen + 1]
    populations[1] .= population

    
    open("logs/evolution_log.txt", "a") do log
        println(log, "\n=== New Simulation $(now()) ===")
        println(log, "Number of generations: $n_gen")
        println(log, "Mutation rate: $(model.mutation_rate)")
        println(log, "Number of construals: $(length(model.construals))")
        if log_level == :detailed
            for (i, c) in enumerate(model.construals) # Skip logging parameters for now
                println(log, "Construal $i: ", c)
            end
            println(log, "Relative fitness of each construal: $(model.fitness)")
        end
        
        for gen in 1:n_gen
            current = populations[gen]
            new = evolution_step(model, fitness_function, current)
            
            if log_level == :detailed
                println(log, "\nGeneration $gen:")
                println(log, "Population distribution: ", current)
                println(log, "After evolution step:")
                println(log, "New population: ", current)
                println(log, "Current fitness values: ", model.fitness)
            end
            
            populations[gen + 1] .= new
        end
        
        println(log, "\n=== Simulation Complete ===\n")
    end
    
    return populations
end

# Update convenience methods
simulate!(model::EvolutionaryModel, fitness_function::FitnessFunction, n_gen::Int, log_level::Symbol=:streamlined) = 
    simulate!(model, fitness_function, initial_population(model), n_gen, log_level)


function find_asymptote(model::EvolutionaryModel, fitness_function::FitnessFunction, population::Vector{Float64}, max_gen::Int, atol::Float64)
    current = copy(population)
    new = similar(current)
    
    for _ in 1:max_gen
        evolution_step!(model, fitness_function, new, current)
        if maximum(abs.(new - current)) < atol
            return new
        end
        current .= new
    end
    
    @warn "Maximum generations reached without convergence"
    return current
end

##### UTILITY FUNCTIONS #####
# Population initialization
function full_construal_population(model::EvolutionaryModel)
    # Initialize with all probability on the full construal (last one)
    result = zeros(length(model.construals))
    result[end] = 1.0  # The last construal is the full one (all true)
    return result
end

function uniform_population(model::EvolutionaryModel)
    ones(length(model.construals)) / length(model.construals)
end

initial_population(model::EvolutionaryModel) = full_construal_population(model)

# Graph and path utilities
nv(model::EvolutionaryModel) = nv(model.full_graph)

function all_paths_from_state(g::AbstractGraph, start; max_depth=typemax(Int))
    reduce(1:max_depth; init=[[start]]) do paths, _
        [[p; n] for p in paths for n in outneighbors(g, p[end])]
    end
end

# Construal utilities
function all_bitvectors(N)
    map(CartesianIndices(Tuple(fill(2, N)))[:]) do c
        BitVector(c.I .== 2)
    end
end

function cartesian_map(f, xs...; reps=1)
    map(f, Iterators.product(repeat(collect(xs), reps)...))
end

function subgraph(construal::BitVector, n_vertex::Int, full_edges::Vector{<:Edge}; directed::Bool=true)
    g = directed ? SimpleDiGraph(n_vertex) : SimpleGraph(n_vertex)
    for i in eachindex(construal)
        if construal[i]
            add_edge!(g, full_edges[i])
        end
    end
    g
end

subgraph(model::EvolutionaryModel, construal::BitVector) = subgraph(construal, nv(model), model.full_edges; 
    directed=is_directed(model.full_graph))

# Task probabilities
function generate_tasks(graph::AbstractGraph; fixed_start::Bool=false)
    n = nv(graph)
    
    if fixed_start
        # If fixed_start, all tasks start from node 1
        all_tasks = [(1, j) for j in 2:n]  # Exclude 1->1
    else
        # Otherwise, all possible start-end pairs
        all_tasks = [(i, j) for i in 1:n for j in 1:n if i != j]
    end    
end

### TODO: Make task_distribution struct?
# - fields: tasks, task_probs
# - constructor: takes graph, task_proportion, fixed_start

function make_task_probs(tasks::Vector{<:Tuple{Int, Int}}, task_proportion::Float64=1.0, shuffle::Bool=true)
    if !(0 < task_proportion ≤ 1)
        throw(ArgumentError("task_proportion must be between 0 and 1"))
    end
    
    n_active = round(Int, task_proportion * length(tasks))
    probs = zeros(length(tasks))
    probs[1:n_active] .= 1.0
    
    if shuffle
        shuffle!(probs)
    end
    
    # Normalize so probabilities sum to 1
    probs ./= sum(probs)
    return probs
end

function make_task_probs(tasks::Vector{<:Tuple{Int, Int}}, included_tasks::Vector{<:Tuple{Int, Int}})
    normalize(Float64[i ∈ findall(∈(included_tasks), tasks) for i in eachindex(tasks)], 1)
end


### Graph transition matrix
function compute_transition_matrix(graph::AbstractGraph)
    n = nv(graph)
    T = zeros(Float64, n, n)
    
    # For each vertex i
    for i in 1:n
        # Get all outgoing neighbors (for undirected graphs, this is all neighbors)
        neighbors = outneighbors(graph, i)
        
        # If vertex has outgoing edges, probability is split evenly among neighbors
        if !isempty(neighbors)
            p = 1.0 / length(neighbors)
            for j in neighbors
                T[i,j] = p
            end
        end
    end
    
    return T
end


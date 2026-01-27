"""
Planning Algorithms for Task Construal Navigation
================================================

This module provides various planning algorithms that agents use to navigate
graphs using their task construals.

Algorithms:
- Random: baseline with no planning
- Greedy: pick cheapest immediate edge (forward/backward)
- BestFirst: Dijkstra with bounded expansions (forward/backward)

All planners return: (path::Vector{Int}, cost::Float64, found::Bool)
"""

using Graphs

export plan_random, plan_greedy_forward, plan_greedy_backward
export plan_bestfirst_forward, plan_bestfirst_backward
export execute_journey, compute_fitness
export ALL_PLANNERS, PLANNER_NAMES

# ============================================================================
# PLANNER REGISTRY
# ============================================================================

const ALL_PLANNERS = [:random, :greedy_fwd, :greedy_bwd, :bestfirst_fwd, :bestfirst_bwd]

const PLANNER_NAMES = Dict(
    :random => "Random",
    :greedy_fwd => "Greedy Forward",
    :greedy_bwd => "Greedy Backward", 
    :bestfirst_fwd => "BestFirst Forward",
    :bestfirst_bwd => "BestFirst Backward"
)

# ============================================================================
# PLANNING ALGORITHMS
# ============================================================================

"""
    plan_random(construal_graph, start, goal, edge_costs, budget) -> (path, cost, found)

Random walk planning: pick a random unvisited neighbor at each step.
Baseline algorithm with no cost consideration.
"""
function plan_random(construal_graph, start, goal, edge_costs, budget)
    pos = start
    path = [start]
    total_cost = 0.0
    visited = Set{Int}([start])
    
    for _ in 1:budget
        pos == goal && return (path, total_cost, true)
        
        neighbors = [n for n in outneighbors(construal_graph, pos) if n ∉ visited]
        isempty(neighbors) && return (path, total_cost, false)
        
        next = rand(neighbors)
        total_cost += edge_costs[Edge(pos, next)]
        push!(path, next)
        push!(visited, next)
        pos = next
    end
    return (path, total_cost, pos == goal)
end

"""
    plan_greedy_forward(construal_graph, start, goal, edge_costs, budget) -> (path, cost, found)

Greedy forward planning: at each step, pick the cheapest immediate edge.
No lookahead - purely myopic cost minimization.
"""
function plan_greedy_forward(construal_graph, start, goal, edge_costs, budget)
    pos = start
    path = [start]
    total_cost = 0.0
    visited = Set{Int}([start])
    
    for _ in 1:budget
        pos == goal && return (path, total_cost, true)
        
        neighbors = [n for n in outneighbors(construal_graph, pos) if n ∉ visited]
        isempty(neighbors) && return (path, total_cost, false)
        
        best = argmin(n -> edge_costs[Edge(pos, n)], neighbors)
        total_cost += edge_costs[Edge(pos, best)]
        push!(path, best)
        push!(visited, best)
        pos = best
    end
    return (path, total_cost, pos == goal)
end

"""
    plan_greedy_backward(construal_graph, start, goal, edge_costs, budget) -> (path, cost, found)

Greedy backward planning: search from goal to start using incoming edges,
then reverse the path. Picks cheapest incoming edge at each step.
"""
function plan_greedy_backward(construal_graph, start, goal, edge_costs, budget)
    pos = goal
    path = [goal]
    total_cost = 0.0
    visited = Set{Int}([goal])
    
    for _ in 1:budget
        pos == start && return (reverse(path), total_cost, true)
        
        neighbors = [n for n in inneighbors(construal_graph, pos) if n ∉ visited]
        isempty(neighbors) && return (Int[], total_cost, false)
        
        best = argmin(n -> edge_costs[Edge(n, pos)], neighbors)
        total_cost += edge_costs[Edge(best, pos)]
        push!(path, best)
        push!(visited, best)
        pos = best
    end
    
    pos == start && return (reverse(path), total_cost, true)
    return (Int[], total_cost, false)
end

"""
    plan_bestfirst_forward(construal_graph, start, goal, edge_costs, budget) -> (path, cost, found)

Best-first (Dijkstra-style) forward planning with bounded node expansions.
Maintains a priority queue ordered by cumulative cost.
"""
function plan_bestfirst_forward(construal_graph, start, goal, edge_costs, budget)
    queue = [(0.0, start, [start])]
    dist = Dict(start => 0.0)
    visited = Set{Int}()
    expansions = 0
    
    while !isempty(queue) && expansions < budget
        sort!(queue, by=x->x[1])
        current_cost, current, path = popfirst!(queue)
        
        current in visited && continue
        push!(visited, current)
        expansions += 1
        
        current == goal && return (path, current_cost, true)
        
        for neighbor in outneighbors(construal_graph, current)
            neighbor in visited && continue
            edge_cost = edge_costs[Edge(current, neighbor)]
            new_cost = current_cost + edge_cost
            if !haskey(dist, neighbor) || new_cost < dist[neighbor]
                dist[neighbor] = new_cost
                push!(queue, (new_cost, neighbor, vcat(path, neighbor)))
            end
        end
    end
    return (Int[], Inf, false)
end

"""
    plan_bestfirst_backward(construal_graph, start, goal, edge_costs, budget) -> (path, cost, found)

Best-first backward planning: Dijkstra from goal to start using incoming edges,
then reverse the path.
"""
function plan_bestfirst_backward(construal_graph, start, goal, edge_costs, budget)
    queue = [(0.0, goal, [goal])]
    dist = Dict(goal => 0.0)
    visited = Set{Int}()
    expansions = 0
    
    while !isempty(queue) && expansions < budget
        sort!(queue, by=x->x[1])
        current_cost, current, path = popfirst!(queue)
        
        current in visited && continue
        push!(visited, current)
        expansions += 1
        
        current == start && return (reverse(path), current_cost, true)
        
        for neighbor in inneighbors(construal_graph, current)
            neighbor in visited && continue
            edge_cost = edge_costs[Edge(neighbor, current)]
            new_cost = current_cost + edge_cost
            if !haskey(dist, neighbor) || new_cost < dist[neighbor]
                dist[neighbor] = new_cost
                push!(queue, (new_cost, neighbor, vcat(path, neighbor)))
            end
        end
    end
    return (Int[], Inf, false)
end

# ============================================================================
# PLANNER DISPATCH
# ============================================================================

"""
    plan(planner::Symbol, construal_graph, start, goal, edge_costs, budget) -> (path, cost, found)

Dispatch to the appropriate planning algorithm based on the planner symbol.
"""
function plan(planner::Symbol, construal_graph, start, goal, edge_costs, budget)
    if planner == :random
        plan_random(construal_graph, start, goal, edge_costs, budget)
    elseif planner == :greedy_fwd
        plan_greedy_forward(construal_graph, start, goal, edge_costs, budget)
    elseif planner == :greedy_bwd
        plan_greedy_backward(construal_graph, start, goal, edge_costs, budget)
    elseif planner == :bestfirst_fwd
        plan_bestfirst_forward(construal_graph, start, goal, edge_costs, budget)
    elseif planner == :bestfirst_bwd
        plan_bestfirst_backward(construal_graph, start, goal, edge_costs, budget)
    else
        error("Unknown planner: $planner. Available: $ALL_PLANNERS")
    end
end

# ============================================================================
# JOURNEY EXECUTION
# ============================================================================

"""
    execute_journey(construal_graph, full_graph, start, goal, edge_costs, planner, budget; 
                    max_steps=30, stuck_penalty=500.0) -> total_cost

Execute a journey from start to goal:
- Plan on the construal graph using the specified planner
- Take opportunistic 1-step shortcuts on the full graph when available
- Return total cost incurred (including penalties for getting stuck)

Parameters:
- max_steps: Maximum steps before giving up (default 30, can be marginalized if rarely hit)
- stuck_penalty: Penalty for getting stuck (default 500.0, should be >> typical journey costs)
"""
function execute_journey(construal_graph, full_graph, start, goal, edge_costs, 
                          planner::Symbol, budget::Int;
                          max_steps::Int=30, stuck_penalty::Float64=500.0)
    pos = start
    total_cost = 0.0
    
    for _ in 1:max_steps
        pos == goal && return total_cost
        
        # Opportunistic: take 1-step shortcut on full graph if available
        if goal in outneighbors(full_graph, pos)
            return total_cost + edge_costs[Edge(pos, goal)]
        end
        
        # Plan on construal
        path, _, found = plan(planner, construal_graph, pos, goal, edge_costs, budget)
        
        if !found || length(path) < 2
            return total_cost + stuck_penalty
        end
        
        # Take first step of planned path
        next_pos = path[2]
        total_cost += edge_costs[Edge(pos, next_pos)]
        pos = next_pos
    end
    
    return total_cost + stuck_penalty
end

# ============================================================================
# FITNESS COMPUTATION
# ============================================================================

"""
    compute_fitness(construal_bits, full_graph, full_edges, edge_costs,
                    tasks, task_probs, planner, budget, scale;
                    subgraph_fn=subgraph) -> fitness

Compute fitness of a construal: exp(-total_journey_cost / scale) averaged over tasks.

Arguments:
- construal_bits: BitVector indicating which edges are in the construal
- full_graph: The complete underlying graph
- full_edges: Vector of all edges in the full graph
- edge_costs: Dict mapping Edge -> cost
- tasks: Vector of (start, goal) tuples
- task_probs: Probability weight for each task
- planner: Planning algorithm to use
- budget: Computational budget for planner
- scale: Temperature parameter for fitness function
- subgraph_fn: Function to extract subgraph from construal bits
"""
function compute_fitness(construal_bits, full_graph, full_edges, edge_costs,
                          tasks, task_probs, planner::Symbol, budget::Int, scale::Float64;
                          subgraph_fn=subgraph)
    n = nv(full_graph)
    construal_graph = subgraph_fn(construal_bits, n, full_edges)
    
    total = 0.0
    for i in 1:length(tasks)
        start, goal = tasks[i]
        prob = task_probs[i]
        cost = execute_journey(construal_graph, full_graph, start, goal, edge_costs, planner, budget)
        total += exp(-cost / scale) * prob
    end
    return total
end

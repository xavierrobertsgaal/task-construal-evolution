"""
Planning Algorithms for Task Construal Navigation
================================================

This module provides Dijkstra-based planning algorithms that agents use to navigate
graphs using their task construals.

Algorithms:
- BestFirst: Dijkstra with cost per node expanded (forward/backward)

All planners return: (path::Vector{Int}, cost::Float64, found::Bool, expansions::Int)
"""

using Graphs
using Random

export plan_bestfirst_forward, plan_bestfirst_backward, plan
export execute_journey, execute_journey_single_plan
export PLANNER_NAMES

# ============================================================================
# PLANNER REGISTRY
# ============================================================================

const PLANNER_NAMES = Dict(
    :bestfirst_fwd => "Dijkstra Forward",
    :bestfirst_bwd => "Dijkstra Backward"
)

# ============================================================================
# PLANNING ALGORITHMS
# ============================================================================

"""
    plan_bestfirst_forward(construal_graph, start, goal, edge_costs, cost_per_node) -> (path, cost, found, expansions)

Dijkstra's algorithm with cost per node expanded.
Maintains a priority queue ordered by cumulative path cost.
"""
function plan_bestfirst_forward(construal_graph, start, goal, edge_costs, cost_per_node::Float64)
    queue = [(0.0, start, [start])]
    dist = Dict(start => 0.0)
    visited = Set{Int}()
    expansions = 0
    
    while !isempty(queue)
        sort!(queue, by=x->x[1])
        current_cost, current, path = popfirst!(queue)
        
        current in visited && continue
        push!(visited, current)
        expansions += 1
        
        current == goal && return (path, current_cost, true, expansions)
        
        for neighbor in shuffle(outneighbors(construal_graph, current))
            neighbor in visited && continue
            edge_cost = edge_costs[Edge(current, neighbor)]
            new_cost = current_cost + edge_cost
            if !haskey(dist, neighbor) || new_cost < dist[neighbor]
                dist[neighbor] = new_cost
                push!(queue, (new_cost, neighbor, vcat(path, neighbor)))
            end
        end
    end
    return (Int[], Inf, false, expansions)
end

"""
    plan_bestfirst_backward(construal_graph, start, goal, edge_costs, cost_per_node) -> (path, cost, found, expansions)

Dijkstra's algorithm backward: from goal to start using incoming edges,
then reverse the path. Uses cost per node expanded.
"""
function plan_bestfirst_backward(construal_graph, start, goal, edge_costs, cost_per_node::Float64)
    queue = [(0.0, goal, [goal])]
    dist = Dict(goal => 0.0)
    visited = Set{Int}()
    expansions = 0
    
    while !isempty(queue)
        sort!(queue, by=x->x[1])
        current_cost, current, path = popfirst!(queue)
        
        current in visited && continue
        push!(visited, current)
        expansions += 1
        
        current == start && return (reverse(path), current_cost, true, expansions)
        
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
    return (Int[], Inf, false, expansions)
end

# ============================================================================
# PLANNER DISPATCH
# ============================================================================

"""
    plan(planner::Symbol, construal_graph, start, goal, edge_costs, cost_per_node) -> (path, cost, found, expansions)

Dispatch to the appropriate planning algorithm based on the planner symbol.
"""
function plan(planner::Symbol, construal_graph, start, goal, edge_costs, cost_per_node::Float64)
    if planner == :bestfirst_bwd
        return plan_bestfirst_backward(construal_graph, start, goal, edge_costs, cost_per_node)
    else
        return plan_bestfirst_forward(construal_graph, start, goal, edge_costs, cost_per_node)
    end
end

# ============================================================================
# JOURNEY EXECUTION
# ============================================================================

"""
    execute_journey(construal_graph, full_graph, start, goal, edge_costs, planner, cost_per_node; 
                    max_steps=30, stuck_penalty=500.0) -> total_cost

Execute a journey from start to goal:
- Plan on the construal graph using Dijkstra's algorithm
- Take opportunistic 1-step shortcuts on the full graph when available
- Return total cost incurred (including penalties for getting stuck)

Parameters:
- cost_per_node: Cost per node expanded during planning
- max_steps: Maximum steps before giving up
- stuck_penalty: Penalty for getting stuck (should be >> typical journey costs)
"""
function execute_journey(construal_graph, full_graph, start, goal, edge_costs, 
                          planner::Symbol, cost_per_node::Float64;
                          max_steps::Int=30, stuck_penalty::Float64=500.0)
    pos = start
    total_cost = 0.0
    
    for _ in 1:max_steps
        pos == goal && return total_cost
        
        # Opportunistic: take 1-step shortcut on full graph if available
        if goal in outneighbors(full_graph, pos)
            return total_cost + edge_costs[Edge(pos, goal)]
        end
        
        # Plan on construal using Dijkstra's
        path, path_cost, found, expansions = plan(planner, construal_graph, pos, goal, edge_costs, cost_per_node)
        
        # Add planning cost (cost per node expanded)
        total_cost += expansions * cost_per_node
        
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

"""
    execute_journey_single_plan(construal_graph, start, goal, edge_costs, cost_per_node;
                                stuck_penalty=500.0) -> total_cost

Simple single-shot journey execution:
- Plan ONCE from start to goal using Dijkstra
- Return path_cost (edges) + expansion_cost (planning)

This matches the analytical model where we do one Dijkstra search.
"""
function execute_journey_single_plan(construal_graph, start, goal, edge_costs, cost_per_node::Float64;
                                     stuck_penalty::Float64=500.0)
    path, path_cost, found, expansions = plan_bestfirst_forward(construal_graph, start, goal, edge_costs, cost_per_node)
    
    if !found
        return stuck_penalty
    end
    
    # Total cost = edge traversal cost + expansion cost
    return path_cost + expansions * cost_per_node
end

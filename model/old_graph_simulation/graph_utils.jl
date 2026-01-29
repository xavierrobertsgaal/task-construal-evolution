"""
Graph Utilities and Custom Graph Generators
============================================

This module provides:
1. Core graph utilities (subgraph extraction)
2. Custom graph generators for cultural evolution experiments
"""

using Graphs

export subgraph, create_detour_trap_graph, create_backbone_tasks, create_all_long_tasks
export create_simplified_graph, create_simplified_tasks, enumerate_construals

# ============================================================================
# CORE GRAPH UTILITIES
# ============================================================================

"""
    subgraph(construal::BitVector, n_vertex::Int, full_edges; directed=true)

Extract a subgraph from a construal bitvector.
Returns a SimpleDiGraph (or SimpleGraph if directed=false) containing only 
the edges where construal[i] is true.
"""
function subgraph(construal::BitVector, n_vertex::Int, full_edges::Vector{<:Edge}; directed::Bool=true)
    g = directed ? SimpleDiGraph(n_vertex) : SimpleGraph(n_vertex)
    for i in eachindex(construal)
        if construal[i]
            add_edge!(g, full_edges[i])
        end
    end
    return g
end

# ============================================================================
# DETOUR TRAP GRAPH
# ============================================================================

"""
    create_detour_trap_graph(; backbone_cost=1, entry_ratio=0.6, continue_ratio=2.0, shortcut_ratio=1.6)

Create a graph with a backbone, detour traps, and one helpful shortcut.

Structure:
- Backbone: nodes 1-10, linear path with cost=backbone_cost (normalized to 1)
- Detour traps: branch from even nodes (2,4,6,8)
  - Entry: cost=backbone_cost * entry_ratio (cheap - the trap!)
  - Continuation: cost=backbone_cost * continue_ratio (expensive)
  - Reconnects to backbone 2 nodes ahead
- Helpful shortcut: 3 ↔ 29 ↔ 7 (via node 29)
  - Total cost: 2 × (backbone_cost * shortcut_ratio) vs backbone 3→7 = 4 × backbone_cost
  - Saves cost when shortcut_ratio < 2.0

Parameters (normalized to remove absolute scale):
- backbone_cost: Base cost unit (default 1, can be any positive number - only ratios matter)
- entry_ratio: Entry cost relative to backbone (default 0.6, was 3/5)
- continue_ratio: Continuation cost relative to backbone (default 2.0, was 10/5)
- shortcut_ratio: Shortcut cost relative to backbone (default 1.6, was 8/5)

Returns: (graph, edges_vec, costs, backbone_mask, shortcut_mask)
"""
function create_detour_trap_graph(; backbone_cost::Real=1.0, entry_ratio::Real=0.6, 
                                   continue_ratio::Real=2.0, shortcut_ratio::Real=1.6)
    # Compute absolute costs from ratios
    entry_cost = backbone_cost * entry_ratio
    continue_cost = backbone_cost * continue_ratio
    shortcut_cost = backbone_cost * shortcut_ratio
    
    n_vertex = 29  # Nodes 1-29 (node 30 was unused/disconnected)
    g = SimpleDiGraph(n_vertex)
    costs = Dict{Edge{Int}, Float64}()
    
    # Backbone: 1 → 2 → 3 → ... → 10
    for i in 1:9
        for (a, b) in [(i, i+1), (i+1, i)]
            add_edge!(g, a, b)
            costs[Edge(a, b)] = backbone_cost
        end
    end
    
    # Detour traps at even nodes
    detour_start = 11
    for (backbone_node, detour_length) in [(2, 4), (4, 5), (6, 4), (8, 5)]
        first_detour = detour_start
        
        # Cheap entry (the trap!)
        for (a, b) in [(backbone_node, first_detour), (first_detour, backbone_node)]
            add_edge!(g, a, b)
            costs[Edge(a, b)] = entry_cost
        end
        
        # Expensive continuation
        for j in 1:(detour_length-1)
            for (a, b) in [(detour_start+j-1, detour_start+j), (detour_start+j, detour_start+j-1)]
                add_edge!(g, a, b)
                costs[Edge(a, b)] = continue_cost
            end
        end
        
        # Reconnect to backbone (cheap exit)
        reconnect_node = backbone_node + 2
        if reconnect_node <= 10
            last_detour = detour_start + detour_length - 1
            for (a, b) in [(last_detour, reconnect_node), (reconnect_node, last_detour)]
                add_edge!(g, a, b)
                costs[Edge(a, b)] = entry_cost
            end
        end
        
        detour_start += detour_length
    end
    
    # Helpful shortcut: 3 ↔ 29 ↔ 7
    # Backbone 3→7 costs 4 × backbone_cost, shortcut costs 2 × shortcut_cost
    # Saves cost when shortcut_ratio < 2.0
    shortcut_node = 29
    for (a, b) in [(3, shortcut_node), (shortcut_node, 3), 
                   (shortcut_node, 7), (7, shortcut_node)]
        add_edge!(g, a, b)
        costs[Edge(a, b)] = shortcut_cost
    end
    
    edges_vec = collect(edges(g))
    backbone_mask = BitVector([src(e) <= 10 && dst(e) <= 10 for e in edges_vec])
    shortcut_mask = BitVector([src(e) == shortcut_node || dst(e) == shortcut_node for e in edges_vec])
    
    # Entry edges: cost equals entry_cost (connect backbone to detour or detour to backbone)
    entry_mask = BitVector([costs[e] ≈ entry_cost && !backbone_mask[i] && !shortcut_mask[i] for (i, e) in enumerate(edges_vec)])
    
    # Continuation edges: cost equals continue_cost (within detour paths)
    continuation_mask = BitVector([costs[e] ≈ continue_cost && !backbone_mask[i] && !shortcut_mask[i] for (i, e) in enumerate(edges_vec)])
    
    return g, edges_vec, costs, backbone_mask, shortcut_mask, entry_mask, continuation_mask
end

"""Standard task set for detour trap graph: traverse the backbone."""
function create_backbone_tasks(; include_reverse::Bool=true)
    tasks = [(1,10), (1,8), (2,10), (3,9), (1,6), (2,8), (4,10)]
    if include_reverse
        tasks = vcat(tasks, [(t[2], t[1]) for t in tasks])
    end
    return tasks
end

"""Generate all tasks with more than min_edges edges that require traversing at least one backbone edge.

A task requires at least one backbone edge if either the start or goal node is in the backbone (nodes 1-10).
This ensures the shortest path must traverse at least one edge where both endpoints are in the backbone.
"""
function create_all_long_tasks(; min_edges::Int=5, include_reverse::Bool=true)
    backbone_nodes = 1:10
    all_nodes = 1:29  # All nodes in the detour trap graph
    tasks = Tuple{Int, Int}[]
    
    for i in all_nodes
        for j in all_nodes
            if i != j
                # Task requires at least one backbone edge if start or goal is in backbone
                requires_backbone = (i in backbone_nodes) || (j in backbone_nodes)
                
                if requires_backbone
                    # Estimate path length: if both in backbone, use backbone distance
                    # Otherwise, estimate minimum path (will be validated by actual graph traversal)
                    if i in backbone_nodes && j in backbone_nodes
                        path_length = abs(j - i)
                    else
                        # Path involves detour/shortcut nodes
                        # Minimum path: distance to nearest backbone node + backbone distance + distance from backbone
                        # For simplicity, use a conservative estimate
                        min_i = i in backbone_nodes ? 0 : 1  # distance to backbone
                        min_j = j in backbone_nodes ? 0 : 1  # distance from backbone
                        backbone_dist = i in backbone_nodes ? abs(j - i) : (j in backbone_nodes ? abs(j - i) : 2)
                        path_length = min_i + backbone_dist + min_j
                    end
                    
                    if path_length > min_edges
                        push!(tasks, (i, j))
                    end
                end
            end
        end
    end
    
    if include_reverse
        # Add reverses, but avoid duplicates
        reverse_tasks = [(t[2], t[1]) for t in tasks if (t[2], t[1]) ∉ tasks]
        tasks = vcat(tasks, reverse_tasks)
    end
    
    return tasks
end

"""
    create_simplified_graph(; edge_cost=1.0, n_goal_nodes=3)

Create a simplified graph with only the specified edges:
- Main path: (1,2), (2,3), (3,4), (4,7), (4,8), (4,9)
- Shortcut: (1,5), (5,6), (6,7)
- Additional goal nodes: (4, 10), (4, 11), ... (4, 6+n_goal_nodes) if n_goal_nodes > 3

Returns: (graph, edges_vec, costs, main_path_mask, shortcut_mask)
- main_path_mask: edges that must be in all construals (1->2, 2->3, 3->4, 4->goals)
- shortcut_mask: marks edges in the shortcut path (1->5, 5->6, 6->7)
"""
function create_simplified_graph(; edge_cost::Real=1.0, n_goal_nodes::Int=3)
    # Base structure: nodes 1-6 for main path and shortcut
    # Goal nodes start at 7, 8, 9, then continue at 10, 11, ...
    # Total vertices: 6 + n_goal_nodes
    n_vertex = 6 + n_goal_nodes
    g = SimpleDiGraph(n_vertex)
    costs = Dict{Edge{Int}, Float64}()
    
    # Main path edges: (1,2), (2,3), (3,4)
    main_path_edges = [(1,2), (2,3), (3,4)]
    
    # Shortcut edges: (1,5), (5,6), (6,7)
    shortcut_edges = [(1,5), (5,6), (6,7)]
    
    # Goal nodes connected to hub (node 4): (4,7), (4,8), (4,9), ...
    goal_edges = [(4, 6 + i) for i in 1:n_goal_nodes]  # 4->7, 4->8, 4->9, ...
    
    # Combine all edges
    base_edge_list = vcat(main_path_edges, shortcut_edges, goal_edges)
    
    for (a, b) in base_edge_list
        add_edge!(g, a, b)
        costs[Edge(a, b)] = edge_cost
    end
    
    edges_vec = collect(edges(g))
    
    # Main path mask: all edges except shortcut edges
    shortcut_mask = BitVector([(src(e) == 1 && dst(e) == 5) || 
                               (src(e) == 5 && dst(e) == 6) || 
                               (src(e) == 6 && dst(e) == 7) for e in edges_vec])
    main_path_mask = .!shortcut_mask
    
    return g, edges_vec, costs, main_path_mask, shortcut_mask
end

"""
    create_simplified_tasks(; n_goal_nodes=3)

Create tasks for the simplified graph:
- Start is always 1
- Goals: 7, 8, 9, and if n_goal_nodes > 3, also 10, 11, ... (6+n_goal_nodes)
"""
function create_simplified_tasks(; n_goal_nodes::Int=3)
    # Goal nodes start at 7 and continue: 7, 8, 9, 10, ...
    goal_nodes = [6 + i for i in 1:n_goal_nodes]
    
    return [(1, goal) for goal in goal_nodes]
end

"""
    enumerate_construals(main_path_mask::BitVector, shortcut_mask::BitVector, n_edges::Int)

Generate all valid construals given main path and shortcut masks.
Main path edges are always included; shortcut edges can be on/off.

Returns: Vector of BitVectors, one for each possible combination of shortcut edges.
"""
function enumerate_construals(main_path_mask::BitVector, shortcut_mask::BitVector, n_edges::Int)
    shortcut_indices = findall(shortcut_mask)
    n_shortcut = length(shortcut_indices)
    construals = BitVector[]
    
    # Generate all 2^n_shortcut combinations
    for bits in 0:(2^n_shortcut - 1)
        c = copy(main_path_mask)
        for (i, idx) in enumerate(shortcut_indices)
            if (bits & (1 << (i-1))) != 0
                c[idx] = true
            end
        end
        push!(construals, c)
    end
    
    return construals
end
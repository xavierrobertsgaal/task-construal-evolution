using Test
include("evolution.jl")
include("plot_utils.jl")

@testset "Evolution Model Tests" begin
    @testset "Graph Creation" begin
        g = messy_tree_digraph(7)
        @test nv(g) == 7
        @test ne(g) == 8  # 6 tree edges + 2 cycle edges
        @test has_edge(g, 2, 3) && has_edge(g, 3, 1)  # Check cycle edges
    end

    @testset "Path Finding" begin
        # Simple path tests
        g = SimpleDiGraph(3)
        add_edge!(g, 1, 2)
        add_edge!(g, 2, 3)
        
        paths1 = all_paths_from_state(g, 1, max_depth=1)
        @test paths1 isa Vector{Vector{Int}}  # Check type
        @test paths1 == [[1, 2]]             # Check content
        
        paths2 = all_paths_from_state(g, 1, max_depth=2)
        @test paths2 == [[1, 2, 3]]
        
        # Cycle tests
        g_cycle = SimpleDiGraph(3)
        add_edge!(g_cycle, 1, 2)
        add_edge!(g_cycle, 2, 3)
        add_edge!(g_cycle, 3, 1)
        
        paths_cycle = all_paths_from_state(g_cycle, 1, max_depth=3)
        @test [1,2,3,1] in paths_cycle  # Should include cycle
        @test length(paths_cycle) == 1   # Only one path of length 4 possible
        
        # Dead end tests
        g_dead = SimpleDiGraph(2)
        paths_dead = all_paths_from_state(g_dead, 1, max_depth=2)
        @test isempty(paths_dead)  # Should return empty array when no paths possible
    end

    @testset "Model Creation" begin
        model = create_model(7, messy_tree_digraph, [(1,7), (1,6)], RolloutFitness(2), 0.05)
        @test model.n_edge == 8
        @test length(model.construals) == 2^8  # All possible edge combinations
        @test length(model.fitness) == length(model.construals)
        @test all(0 .<= model.fitness .<= 1)  # Fitness should be between 0 and 1
    end

    @testset "Evolution Step" begin
        model = create_model(7, messy_tree_digraph, [(1,7)], RolloutFitness(2), 0.05)
        initial_pop = full_construal_population(model)
        @test sum(initial_pop) ≈ 1.0  # Population should sum to 1
        
        new_pop = evolution_step(model, RolloutFitness(2), initial_pop)
        @test sum(new_pop) ≈ 1.0  # New population should also sum to 1
        @test all(0 .<= new_pop .<= 1)  # All probabilities should be valid
    end
end
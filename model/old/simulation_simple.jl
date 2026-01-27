using Random        # For seed
using JLD2          # For saving/loading data
using Graphs        # For graph operations
using GraphPlot     # For gplot visualization
using Test          # For testing

include("evolution.jl")
include("plot_utils.jl")

# Random seed
Random.seed!(123)

# Set logging level
LOG_LEVEL = :streamlined

# Define parameters to test
config = Dict(
    "n_vertex" => 7,
    "mutation_rate" => 0.05,
    "n_gen" => 20,
    "fitness_functions" => [RolloutFitness(2)],
    "tasks" => Dict(
        "right_side_only" => [(1, 7), (1, 6)],
        "all_terminal_nodes" => [(1, 7), (1, 6), (1, 4), (1, 5)],
        "pruned_terminal_nodes" => [(1, 7), (1, 5)]
    ),
    "graph_generators" => [messy_tree_digraph]
)

# Try to load existing data
all_sim_data = Dict()
all_models = Dict()
if isfile("all_sim_data.jld2")
    loaded_data = load("all_sim_data.jld2")
    all_sim_data = loaded_data["all_sim_data"]
    all_models = loaded_data["all_models"]
    println("Loaded existing simulation data")
end

results = Dict{String, Tuple{EvolutionaryModel, Vector{Vector{Float64}}}}()

# Loop over graph_generators, fitness_functions, and tasks
for graph_generator in config["graph_generators"]
    for fitness_function in config["fitness_functions"]
        for (task_name, task_set) in config["tasks"]
            key = "graph_$(graph_generator)($(config["n_vertex"]))_fitness_$(fitness_function)_task_$(task_name)"
            if !haskey(all_sim_data, key)
                println("Running new simulation with parameters: $key")
                model = create_model(config["n_vertex"], graph_generator, task_set,
                    fitness_function, config["mutation_rate"])
                sim_data = simulate!(model, fitness_function, config["n_gen"])
                
                all_models[key] = model
                all_sim_data[key] = sim_data

                jldsave("all_sim_data.jld2"; all_sim_data, all_models)
            end
            results[key] = (all_models[key], all_sim_data[key])
        end
    end
end

println("Log file size: ", round(filesize("logs/evolution_log.txt") / (1024 * 1024), digits=2), " MB")

# ===== PLOTTING AND ANALYSIS SECTION =====

# Print edge probability tables
println("\nEdge Inclusion Probabilities:")
println("============================")

for (key, (model, populations)) in results
    println("\nResults for: $key")
    println("-----------------")
    
    # Get edge list for reference
    edge_list = collect(edges(model.full_graph))
    
    # Calculate probabilities for specific generations
    gens_to_show = 1:5:41
    
    # Create header
    print("Edge\t")
    for gen in gens_to_show
        print("Gen $gen\t")
    end
    println()
    
    # Print probabilities for each edge
    for (edge_idx, edge) in enumerate(edge_list)
        print("$(src(edge))->$(dst(edge))\t")
        for gen in gens_to_show
            if gen <= length(populations)
                prob = sum(model.construals[i][edge_idx] * populations[gen][i] 
                          for i in eachindex(populations[gen]))
                print("$(round(prob, digits=4))\t")
            else
                print("N/A\t")
            end
        end
        println()
    end
end

# Generate plots for each model
for (key, (model, populations)) in results
    # Create and save evolution summary plot
    # plot_evolution_summary(model, key, populations, "Evolution Summary for $key")
    
    # Generate individual graph evolution plots
    plots = generate_individual_graphs(model, key, populations)
    for (i, plot) in enumerate(plots)
        save("figures/graph_evolution_$(key)_gen_$i.png", plot)
    end
end


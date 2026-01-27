using Graphs
using JSON
using Random

include("ferry_network.jl")

line_costs = 3.0:0.5:20.0

weight_combinations = [
    [w1, w2, w3]
    for w1 in line_costs
    for w2 in (w1 + 0.5):0.5:20.5 # at least a 0.5 second difference between lines
    for w3 in (w2 + 0.5):0.5:21.0
]

results = [
    let
        ferry_network = create_ferry_network(weights, 14)
        analysis = analyze_task_costs(ferry_network)
        Dict(
            "weights" => weights,
            "speedship_only" => analysis["speedship_only"]["mean_cost"],
            "speedship_and_cutter" => analysis["speedship_and_cutter"]["mean_cost"],
            "all_lines" => analysis["all_lines"]["mean_cost"],
            "count_length_1_speedship_only" => analysis["speedship_only"]["count_length_1"],
            "count_length_1_speedship_and_cutter" => analysis["speedship_and_cutter"]["count_length_1"],
            "count_length_1_all_lines" => analysis["all_lines"]["count_length_1"],
            "count_infeasible_speedship_only" => analysis["speedship_only"]["count_infeasible"],
            "count_infeasible_speedship_and_cutter" => analysis["speedship_and_cutter"]["count_infeasible"],
            "count_infeasible_all_lines" => analysis["all_lines"]["count_infeasible"],
        )
    end
    for weights in weight_combinations
]

# only include the results that have:
# - a gain from speedship_only to speedship_and_cutter of > 40%
# - a gain from speedship_and_cutter to all_lines of 3-10%
filtered_results = filter(results) do result
    cost_1 = result["speedship_only"]
    cost_2 = result["speedship_and_cutter"]
    cost_3 = result["all_lines"]
    
    # Check that all costs are finite
    isfinite(cost_1) && isfinite(cost_2) && isfinite(cost_3) &&
    # > 40% improvement from 1 to 2 lines
    (cost_1 - cost_2) / cost_1 > 0.4 &&
    # 3-10% improvement from 2 to 3 lines
    (cost_2 - cost_3) / cost_2 > 0.03 &&
    (cost_2 - cost_3) / cost_2 < 0.1
end

println("Found $(length(filtered_results)) results matching criteria ($(round(length(filtered_results) / length(results) * 100, digits=2))%)")

top_results = sort(filtered_results, by = r -> r["weights"][1])[1:10]

for (i, result) in enumerate(top_results)
    println()
    println("Result #$i")
    println("  Weights: ", result["weights"])
    println("  Mean cost, speedship only: ", round(result["speedship_only"], digits=3))
    println("  Mean cost, speedship and cutter: ", round(result["speedship_and_cutter"], digits=3), " (improvement: $(round((result["speedship_only"] - result["speedship_and_cutter"]) / result["speedship_only"] * 100, digits=2))%)")
    println("  Mean cost, all lines: ", round(result["all_lines"], digits=3), " (improvement: $(round((result["speedship_and_cutter"] - result["all_lines"]) / result["speedship_and_cutter"] * 100, digits=2))%)")
    println("  # length-1, speedship only: $(result["count_length_1_speedship_only"]), speedship and cutter: $(result["count_length_1_speedship_and_cutter"]), all lines: $(result["count_length_1_all_lines"])")
    println("  # infeasible, speedship only: $(result["count_infeasible_speedship_only"]), speedship and cutter: $(result["count_infeasible_speedship_and_cutter"]), all lines: $(result["count_infeasible_all_lines"])")
end 

# Save down the results in a JSON file
open("results.json", "w") do f
    JSON.print(f, filtered_results, 2)
end


# Save down the 98 tasks in (start, end) format with 0-indexing
tasks = analyze_task_costs(create_ferry_network(top_results[1]["weights"], 14))["tasks"]
shuffled_tasks = shuffle(tasks)
open("tasks.json", "w") do f
    JSON.print(f, [Dict("start" => start-1, "end" => goal-1) for (start, goal) in shuffled_tasks], 2)
end
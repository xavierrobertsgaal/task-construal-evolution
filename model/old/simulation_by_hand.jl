### OLD SANITY CHECK: 3 CONSTRUALS, 2 TASKS (FOR COMPARISON) ### 
task_prob_sanity_check = [.2, .8]
fitness_sanity_check = [
    5 5  # normal
    9 4  # advantage rare task
    1 6  # disadvantage rare task
]

@assert (fitness_sanity_check * task_prob_sanity_check) ≈ [5, 5, 5]  # all the same in expectation

"""
Version of selection_probabilities that does not depend on the model struct
"""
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
ggsave("plots/selection_probabilities_sanity_check.png", width = 6, height = 4.5, dpi = 150)
"""

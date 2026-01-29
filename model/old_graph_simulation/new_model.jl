function evolution_step(model::EvolutionaryModel, selection_probabilities::Vector{Float64})
    idx = eachindex(model.construals)
    new = map(idx) do to
        sum(idx) do from
            selection_probabilities[from] * model.mutation[from, to]
        end
    end

    new ./= sum(new)
    return new
end
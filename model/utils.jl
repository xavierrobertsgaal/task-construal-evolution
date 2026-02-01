using LinearAlgebra
using Distributed

export barycentric_to_cartesian, displacement_to_cartesian, dataframe, grid

function barycentric_to_cartesian(f1, f2, f3)
    x = f2 + f3 / 2
    y = f3 * sqrt(3) / 2
    (x, y)
end

function displacement_to_cartesian(df1, df2, df3)
    dx = df2 + df3 / 2
    dy = df3 * sqrt(3) / 2
    (dx, dy)
end

# Fred's utils

function grid(;kws...)
    X = map(Iterators.product(values(kws)...)) do x
        (; zip(keys(kws), x)...)
    end
    X
end

function dataframe(f, params; parallel=false, pbar=@isdefined(progress_map) && parallel)

    map_fun = if pbar
        parallel ? progress_pmap : progress_map
    else
        parallel ? pmap : map
    end

    results = map_fun(f, params)

    mapreduce(vcat, params, results) do prm, res
        ismissing(res) && return missing
        if res isa NamedTuple
            return [(;prm..., res...)]
        elseif res isa Vector{<:NamedTuple}
            map(res) do row
                ismissing(res) && return missing
                (;prm..., row...)
            end
        else
            (;prm..., value=res)
        end
    end |> skipmissing |> collect |> DataFrame
end
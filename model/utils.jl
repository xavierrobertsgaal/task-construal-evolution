using LinearAlgebra

export barycentric_to_cartesian, displacement_to_cartesian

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
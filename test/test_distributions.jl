# This file is a part of ValueShapes.jl, licensed under the MIT License (MIT).

using ValueShapes
using Test

using Distributions


@testset "distributions" begin
    @test Base.get_extension(ValueShapes, :ValueShapesDistributionsExt) isa Module

    @test @inferred(varshape(Normal())) == ScalarShape{Real}()
    @test @inferred(varshape(Poisson())) == ScalarShape{Real}()
    @test @inferred(varshape(MvNormal([2. 1.; 1. 3.]))) == ArrayShape{Real}(2)
    @test @inferred(varshape(MatrixBeta(4, 6, 6))) == ArrayShape{Real}(4, 4)

    # Unshaped distributions are multivariate, with the flat variates of the original:
    d_uv = Weibull(2.0, 1.5)
    @test unshaped(d_uv) isa Distribution{Multivariate}
    @test logpdf(unshaped(d_uv), [0.7]) ≈ logpdf(d_uv, 0.7)

    d_mv = MvNormal([2. 1.; 1. 3.])
    @test @inferred(unshaped(d_mv)) === d_mv

    d_mat = MatrixNormal([1.0 2.0 3.0; 4.0 5.0 6.0], [2.0 0.5; 0.5 1.0], [1.0 0.2 0.1; 0.2 2.0 0.3; 0.1 0.3 1.5])
    X = [0.5 1.5 2.5; 3.5 4.5 5.5]
    @test unshaped(d_mat) isa Distribution{Multivariate}
    @test logpdf(unshaped(d_mat), unshaped(X, varshape(d_mat))) ≈ logpdf(d_mat, X)

    for d in (d_uv, d_mv, d_mat)
        @test varshape(unshaped(d)) == ArrayShape{Real}(totalndof(varshape(d)))
    end
end

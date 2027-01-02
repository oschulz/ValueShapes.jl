# This file is a part of ValueShapes.jl, licensed under the MIT License (MIT).

using ValueShapes
using Test

using ArraysOfArrays
using Distributions: Normal
using JLArrays: jl
using MeasureBase: asmeasure, productmeasure
import GPUArraysCore
using GPUArraysCore: AnyGPUArray

@testset "device arrays" begin
    # JLArrays stand in for GPU arrays. With scalar indexing disallowed, code
    # that falls back to elementwise host implementations fails on them:
    GPUArraysCore.allowscalar(false)

    vs = NamedTupleShape(
        a = ScalarShape{Real}(), b = ArrayShape{Real}(2, 3), c = ConstValueShape(42),
        d = NamedTupleShape(e = ScalarShape{Real}(), f = ArrayShape{Real}(2))
    )
    n = totalndof(vs)

    on_host(x) = x
    on_host(x::AbstractArray) = Array(x)
    on_host(x::NamedTuple) = map(on_host, x)

    @testset "single variates" begin
        x_host = Float32.(1:n)
        x = jl(x_host)

        nt = @inferred vs(x)
        @test on_host(nt) == vs(x_host)
        @test nt.a isa Float32 && nt.d.e isa Float32
        @test nt.b isa AnyGPUArray && nt.d.f isa AnyGPUArray

        @test @inferred(vs.a(x)) === x_host[1]
        @test vs.b(x) isa AnyGPUArray
        @test Array(vs.b(x)) == vs.b(x_host)
        @test on_host(vs.d(x)) == vs.d(x_host)
        @test @inferred(ScalarShape{Real}()(jl(Float32[3]))) === 3f0

        x_snt = ShapedAsNT(x, vs)
        @test x_snt.a === x_host[1]
        @test x_snt.c == 42
        @test Array(x_snt.d.f) == x_host[9:10]
        @test on_host(x_snt[]) == vs(x_host)
        @test unshaped(x_snt) === x

        # Array-valued components are views of the flat data:
        y = jl(x_host)
        vs(y).d.f .= 0
        @test Array(y) == Float32[1, 2, 3, 4, 5, 6, 7, 8, 0, 0]

        # Array-valued fields can be set on the device:
        y = jl(x_host)
        y_snt = ShapedAsNT(y, vs)
        y_snt.b = jl(fill(7f0, 2, 3))
        @test Array(y) == Float32[1, 7, 7, 7, 7, 7, 7, 8, 9, 10]
    end

    @testset "batches" begin
        M_host = reshape(Float32.(1:5n), n, 5)
        X_host = vs.(VectorOfSimilarVectors(M_host))
        X = vs.(VectorOfSimilarVectors(jl(M_host)))

        @test Array(X.a) == X_host.a
        @test Array(flatview(X.b)) == flatview(X_host.b)
        @test Array(flatview(X.d.f)) == flatview(X_host.d.f)
        @test X.c == X_host.c
        @test on_host(X[2]) == X_host[2]
        @test flatview(unshaped.(X)) isa AnyGPUArray
        @test Array(flatview(unshaped.(X))) == M_host
    end

    @testset "measures" begin
        μ = jl(productmeasure([asmeasure(Normal(m, 1f0)) for m in Float32.(1:3)]))
        @test varshape(μ) == ArrayShape{Real}(3)
    end
end

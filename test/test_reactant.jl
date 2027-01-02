# This file is a part of ValueShapes.jl, licensed under the MIT License (MIT).

# Must be set before Reactant loads XLA, which otherwise grabs most GPU memory:
haskey(ENV, "XLA_REACTANT_GPU_MEM_FRACTION") || (ENV["XLA_REACTANT_GPU_MEM_FRACTION"] = "0.4")

using ValueShapes
using Test

using ArraysOfArrays
import GPUArraysCore
import Reactant

# CPU is available everywhere and sufficient to test tracing compatibility:
Reactant.set_default_backend("cpu")

# Top-level functions, Reactant traces them more reliably than closures:
_rct_shape() = NamedTupleShape(
    a = ScalarShape{Real}(), b = ArrayShape{Real}(2, 3), c = ConstValueShape(42),
    d = NamedTupleShape(e = ScalarShape{Real}(), f = ArrayShape{Real}(2))
)

_rct_f_fields(v) = v.a^2 + sum(abs2, v.b) * v.c + v.d.e * sum(v.d.f)
_rct_f_nt(x) = _rct_f_fields(_rct_shape()(x))
_rct_f_snt(x) = _rct_f_fields(ShapedAsNT(x, _rct_shape()))
_rct_f_acc(x) = (vs = _rct_shape(); vs.a(x)^2 + sum(abs2, vs.b(x)) + vs.d(x).e)
_rct_f_scalar(x) = ScalarShape{Real}()(x)^2
_rct_f_batch(M) = (X = _rct_shape().(VectorOfSimilarVectors(M)); sum(X.a .* X.d.e) + sum(flatview(X.b)) + sum(flatview(X.d.f)))
_rct_f_unshaped(M) = 2 .* flatview(unshaped.(_rct_shape().(VectorOfSimilarVectors(M))))
_rct_f_flatbatch(M) = sum(flatview(ArrayShape{Real}(size(M, 1)).(VectorOfSimilarVectors(M))))
_rct_f_out_of_range(x) = ValueAccessor(ScalarShape{Real}(), length(x))(x)

# Records types that only exist during tracing. The constant is wider than
# the flat data:
const _rct_realnumtypes = Dict{Symbol,Type}()
_rct_realnum_shape() = NamedTupleShape(a = ScalarShape{Real}(), c = ConstValueShape(0.5))
_rct_f_realnum_snt(x) = (v = ShapedAsNT(x, _rct_realnum_shape()); _rct_realnumtypes[:snt] = realnumtype(typeof(v)); v.a)
_rct_f_realnum_batch(M) = (X = _rct_realnum_shape().(VectorOfSimilarVectors(M)); _rct_realnumtypes[:batch] = realnumtype(typeof(X)); sum(X.a))

@testset "reactant" begin
    # As in scripts, where Reactant doesn't allow scalar indexing of traced arrays:
    GPUArraysCore.allowscalar(false)

    n = totalndof(_rct_shape())
    x = Float32.(1:n) ./ 4
    xr = Reactant.to_rarray(x)

    @testset "$f" for f in (_rct_f_nt, _rct_f_snt, _rct_f_acc)
        f_compiled = Reactant.@compile f(xr)
        @test Float32(f_compiled(xr)) ≈ f(x)
    end

    x1 = Float32[3]
    x1r = Reactant.to_rarray(x1)
    f_scalar_compiled = Reactant.@compile _rct_f_scalar(x1r)
    @test Float32(f_scalar_compiled(x1r)) ≈ _rct_f_scalar(x1)
    # Reactant doesn't check the bounds of scalar reads:
    @test_throws BoundsError Reactant.@compile _rct_f_out_of_range(x1r)

    M = reshape(Float32.(1:5n) ./ 16, n, 5)
    Mr = Reactant.to_rarray(M)
    f_batch_compiled = Reactant.@compile _rct_f_batch(Mr)
    @test Float32(f_batch_compiled(Mr)) ≈ _rct_f_batch(M)
    f_unshaped_compiled = Reactant.@compile _rct_f_unshaped(Mr)
    @test Array(f_unshaped_compiled(Mr)) ≈ _rct_f_unshaped(M)
    f_flatbatch_compiled = Reactant.@compile _rct_f_flatbatch(Mr)
    @test Float32(f_flatbatch_compiled(Mr)) ≈ _rct_f_flatbatch(M)

    # The real numbers of traced values are traced numbers:
    R = Reactant.TracedRNumber{Float32}
    @test realnumtype(R) == R
    @test realnumtype(Reactant.TracedRArray{Float32,1}) == R
    @test realnumtype(@NamedTuple{a::R, b::Reactant.TracedRArray{Float32,2}, c::Int}) == R
    # Shaped wrappers have the real numbers of their flat data:
    Reactant.@compile _rct_f_realnum_snt(x1r)
    Reactant.@compile _rct_f_realnum_batch(Reactant.to_rarray(Float32[1 2 3]))
    @test _rct_realnumtypes[:snt] == R
    @test _rct_realnumtypes[:batch] == R
end

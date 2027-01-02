# This file is a part of ValueShapes.jl, licensed under the MIT License (MIT).

using ValueShapes
using Test

@testset "valueaccessor" begin
    acc = @inferred ValueAccessor(ArrayShape{Real}(2,3), 2)
    @test @inferred(valshape(acc)) == ArrayShape{Real,2}((2, 3))
    data = [1, 2, 3, 4, 5, 6, 7, 8, 9]
    @test @inferred(data[acc]) == [3 5 7; 4 6 8]

    # Accessors that reach beyond the data:
    @test_throws BoundsError ValueAccessor(ScalarShape{Real}(), 1)([1.0])
    @test_throws BoundsError ValueAccessor(ArrayShape{Real}(2), 1)([1.0, 2.0])

    @test_throws ArgumentError Broadcast.broadcastable(acc)

    @test @inferred(size(acc)) == getproperty(getproperty(acc, :shape), :dims)

    @test @inferred(length(acc)) == length(getproperty(acc, :shape))

    # The fields are part of the API:
    @test acc.shape == ArrayShape{Real}(2, 3)
    @test acc.offset == 2
    @test acc.len == @inferred(totalndof(acc)) == 6
    @test (1:9)[acc.offset .+ (1:acc.len)] == vec(data[acc])

    @test @inferred(ValueShapes.default_unshaped_eltype(acc)) == @inferred(ValueShapes.default_unshaped_eltype(getproperty(acc, :shape)))

    let acc2 = ValueAccessor(ArrayShape{Real}(2,3), 2), acc3 = ValueAccessor(ArrayShape{Real}(2,3), 3)
        @test acc == acc2
        @test isequal(acc, acc2)
        @test hash(acc) == hash(acc2)
        @test acc != acc3
    end
end

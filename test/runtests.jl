# This file is a part of ValueShapes.jl, licensed under the MIT License (MIT).

import Test

# Reactant only supports 64-bit Linux and macOS and Julia 1.10's parallel
# precompilation is prone to deadlock on Reactant's large extension set.
# Installing it may change the versions of other packages, so this has to
# happen before any of them are loaded:
const _test_reactant = Sys.islinux() && Sys.ARCH === :x86_64 &&
    isempty(VERSION.prerelease) && VERSION >= v"1.11"
if _test_reactant
    import Pkg
    Base.identify_package("Reactant") === nothing && Pkg.add("Reactant")
end

Test.@testset "Package ValueShapes" begin
    include("test_aqua.jl")
    include("test_value_shape.jl")
    include("test_value_accessor.jl")
    include("test_scalar_shape.jl")
    include("test_array_shape.jl")
    include("test_const_value_shape.jl")
    include("test_named_tuple_shape.jl")
    include("test_functions.jl")
    include("test_distributions.jl")
    include("test_measurebase_ext.jl")
    # JLArrays can't run kernels on 32-bit systems, its OpenCL backend lacks
    # SPIR-V support there:
    Sys.WORD_SIZE == 64 && include("test_device_arrays.jl")
    _test_reactant && include("test_reactant.jl")
    # Mooncake's compilation latency on Julia v1.10 makes its tests impractically
    # slow, run them on newer Julia versions only:
    VERSION >= v"1.11" && include("test_mooncake.jl")
end # testset

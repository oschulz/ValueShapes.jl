# This file is a part of ValueShapes.jl, licensed under the MIT License (MIT).

module ValueShapesGPUArraysCoreExt

using ValueShapes
using ValueShapes: RealNum
using GPUArraysCore: AnyGPUArray, @allowscalar

# A scalar component of a variate on a GPU becomes a number on the host:
Base.@propagate_inbounds ValueShapes._scalar_getindex(data::AnyGPUArray{<:RealNum,1}, i::Integer) =
    @allowscalar data[i]

end # module ValueShapesGPUArraysCoreExt

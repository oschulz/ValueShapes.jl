# This file is a part of ValueShapes.jl, licensed under the MIT License (MIT).

module ValueShapesReactantExt

using ValueShapes
import Reactant

# A scalar component of a traced variate becomes a traced number:
Base.@propagate_inbounds ValueShapes._scalar_getindex(data::Reactant.AnyTracedRArray{<:Any,1}, i::Integer) =
    Reactant.@allowscalar data[i]

end # module ValueShapesReactantExt

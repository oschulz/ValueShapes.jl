# This file is a part of ValueShapes.jl, licensed under the MIT License (MIT).

module ValueShapesMeasureBaseExt

using ValueShapes
using ValueShapes: AbstractValueShape, ScalarShape, ArrayShape, ConstValueShape, NamedTupleShape, ShapedAsNT
using FunctionChains: FunctionChain, fchainfs
using InverseFunctions: inverse
using OneTwoMany: firstarg, secondarg
using Random: Xoshiro
import MeasureBase
using MeasureBase: AbstractMeasure, Dirac, ProductMeasure, PowerMeasure, PushforwardMeasure, TransportFunction
using MeasureBase: DensityMeasure, AbstractWeightedMeasure, RestrictedMeasure, CombinedMeasure, NoMSpaceElementSize, Bind
using MeasureBase: basemeasure, pushfwd, testvalue, marginals, mspace_elsize, mspace_flatsize
using MeasureBase: boundmeasure, bindkernel, combinedmeasures, valuecombinator

# The shape of a measure's variates, structural where the measure declares
# its variate layout, from a test value otherwise (real-valued shapes,
# whatever the element type of the test value):
ValueShapes.varshape(μ::AbstractMeasure) = _declared_shape(μ, mspace_flatsize(μ))
ValueShapes.varshape(μ::Dirac) = _const_shape(MeasureBase.atomof(μ))
ValueShapes.varshape(μ::ProductMeasure{<:NamedTuple}) = NamedTupleShape(map(varshape, marginals(μ)))
ValueShapes.varshape(μ::Union{ProductMeasure{<:AbstractArray},PowerMeasure}) =
    _array_variate_shape(μ, mspace_elsize(μ), mspace_flatsize(μ))
ValueShapes.varshape(μ::PushforwardMeasure) = _image_shape(μ, _outermost_function(MeasureBase.gettransform(μ)))
ValueShapes.varshape(μ::Union{DensityMeasure,AbstractWeightedMeasure,RestrictedMeasure}) = varshape(basemeasure(μ))

# Named tuples of constants keep their structure:
_const_shape(x) = ConstValueShape(x)
_const_shape(x::NamedTuple) = NamedTupleShape(map(_const_shape, x))

# The flat storage of an array of real numbers has the size of the array.
# Arrays of arrays and arrays of named tuples have no shape:
_array_variate_shape(μ, elsz, flatsz) =
    _int_size(elsz) == _int_size(flatsz) ? _flat_shape(μ, flatsz) : _throw_no_array_shape()
_array_variate_shape(μ, elsz, flatsz::NoMSpaceElementSize) = _flat_shape(μ, flatsz)

_throw_no_array_shape() = throw(ArgumentError("Measures over arrays of non-scalar values have no value shape"))

# MeasureBase chains the transforms of nested pushforwards, the outermost
# function sets the shape. An empty chain has no such function:
_outermost_function(f) = f
_outermost_function(f::FunctionChain) = _outermost_function(_last_function(fchainfs(f)))

_last_function(fs::Union{Tuple,AbstractVector}) = isempty(fs) ? nothing : last(fs)
_last_function(fs) = foldl((_, f) -> f, fs; init = nothing)

_image_shape(μ, vs::AbstractValueShape) = vs
_image_shape(μ, f::TransportFunction) = varshape(MeasureBase.transport_target(f))
_image_shape(μ, f) = _declared_shape(μ, mspace_flatsize(μ))

_declared_shape(μ, ::Tuple{}) = ScalarShape{Real}()
_declared_shape(μ, sz) = _flat_shape(μ, sz)

_flat_shape(μ, sz) = ArrayShape{Real}(_int_size(sz)...)
_flat_shape(μ, ::NoMSpaceElementSize) = _shape_of_value(testvalue(μ))

_int_size(sz) = map(Int, Tuple(sz))

_shape_of_value(::Real) = ScalarShape{Real}()
_shape_of_value(x::AbstractArray{<:Real}) = ArrayShape{Real}(size(x)...)
_shape_of_value(x::AbstractArray) = eltype(x) <: Number ? valshape(x) : _throw_no_array_shape()
_shape_of_value(x::NamedTuple) = NamedTupleShape(map(_shape_of_value, x))
_shape_of_value(x) = valshape(x)

# Binds and combined measures combine the variates of two measures. Their
# shapes follow from the value combinator and the two measures:
ValueShapes.varshape(μ::Union{Bind,CombinedMeasure}) = _combined_shape(valuecombinator(μ), μ)

# A measure that keeps only one of the two variates has its shape, the other
# variate doesn't need to have a shape:
_combined_shape(::typeof(firstarg), μ) = _of_primary(varshape, μ)
_combined_shape(::typeof(secondarg), μ) = _of_secondary(varshape, μ)
_combined_shape(::typeof(merge), μ) = _merged_shape(_of_primary(varshape, μ), _of_secondary(varshape, μ))
_combined_shape(::typeof(vcat), μ) = ArrayShape{Real}(_of_primary(_vcat_length, μ) + _of_secondary(_vcat_length, μ))
_combined_shape(f_c, μ) = throw(ArgumentError("Variate shapes of values combined via $f_c are not supported"))

# A property of the primary and of the secondary measure:
_of_primary(f, μ::CombinedMeasure) = f(first(combinedmeasures(μ)))
_of_secondary(f, μ::CombinedMeasure) = f(last(combinedmeasures(μ)))
_of_primary(f, μ::Bind) = f(boundmeasure(μ))

# A bind only has a fixed shape if its secondary measure doesn't change the
# shape of its variates with the primary variate. This is checked at the test
# value and at a random draw of the primary measure:
function _of_secondary(f, μ::Bind)
    α = boundmeasure(μ)
    y = f(_secondary_measure(μ, testvalue(α)))
    y == f(_secondary_measure(μ, rand(Xoshiro(0), α))) ||
        throw(ArgumentError("Bind has no fixed variate shape, the shape depends on the primary variate"))
    return y
end

_secondary_measure(μ::Bind, a) = MeasureBase.kernelmeasure(bindkernel(μ), a)

function _merged_shape(vs_a::NamedTupleShape, vs_b::NamedTupleShape)
    isdisjoint(keys(vs_a), keys(vs_b)) || throw(ArgumentError("Can't merge variate shapes that share field names"))
    merge(vs_a, vs_b)
end
_merged_shape(::AbstractValueShape, ::AbstractValueShape) =
    throw(ArgumentError("Only variates with named tuple shapes can be merged"))

# The number of elements that vcat takes from a variate, it flattens arrays
# and named tuples. Constants take up space like free components:
_vcat_length(μ::AbstractMeasure) = _vcat_length(μ, mspace_flatsize(μ))
_vcat_length(μ, sz) = prod(_int_size(sz))
_vcat_length(μ, ::NoMSpaceElementSize) = _vcat_length(varshape(μ))
_vcat_length(::Union{ScalarShape{<:Real},ConstValueShape{<:Real}}) = 1
_vcat_length(vs::ArrayShape{<:Real}) = totalndof(vs)
_vcat_length(vs::ConstValueShape{<:AbstractArray{<:Real}}) = length(vs.value)
_vcat_length(vs::NamedTupleShape) = sum(acc -> _vcat_length(acc.shape), values(vs); init = 0)

# The measure over the flat vectors of its variates, and back:
ValueShapes.unshaped(μ::AbstractMeasure) = _unshaped(μ, varshape(μ))
_unshaped(μ, ::ArrayShape{<:Real,1}) = μ
_unshaped(μ, vs::AbstractValueShape) = pushfwd(inverse(vs), μ; varsize = (totalndof(vs),))

function ValueShapes.unshaped(μ::AbstractMeasure, vs::AbstractValueShape)
    varshape(μ) <= vs || throw(ArgumentError("Shape of the measure is not compatible with the given shape"))
    unshaped(μ)
end
ValueShapes.unshaped(μ::AbstractMeasure, vs::ConstValueShape) = invoke(unshaped, Tuple{AbstractMeasure,AbstractValueShape}, μ, vs)

(vs::AbstractValueShape)(μ::AbstractMeasure) = pushfwd(vs, μ; varsize = _varsize(vs))

# The sizes of numbers and arrays are declared, so MeasureBase doesn't have
# to learn them from a test value. Other variates have no size:
_varsize(::ScalarShape{<:Real}) = ()
_varsize(vs::ArrayShape{<:Real}) = size(vs)
_varsize(::AbstractValueShape) = nothing

# Keeps the constants of the shape as they are:
MeasureBase.convert_realtype(::Type{T}, x::ShapedAsNT) where {T<:Real} =
    ShapedAsNT(MeasureBase.convert_realtype(T, unshaped(x)), valshape(x))

# Transports know the shape of their results:
ValueShapes.resultshape(f::TransportFunction, ::AbstractValueShape) = varshape(MeasureBase.transport_target(f))

end # module

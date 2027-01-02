# This file is a part of ValueShapes.jl, licensed under the MIT License (MIT).

module ValueShapesMeasureBaseExt

using ValueShapes
using ValueShapes: AbstractValueShape, ScalarShape, ArrayShape, ConstValueShape, NamedTupleShape, ShapedAsNT
using FunctionChains: FunctionChain, fchainfs
using InverseFunctions: inverse
using Random: Xoshiro
import MeasureBase
using MeasureBase: AbstractMeasure, Dirac, ProductMeasure, PowerMeasure, PushforwardMeasure, TransportFunction
using MeasureBase: DensityMeasure, AbstractWeightedMeasure, RestrictedMeasure, CombinedMeasure, NoMSpaceElementSize, Bind
using MeasureBase: basemeasure, pushfwd, testvalue, marginals, mspace_elsize, mspace_flatsize
using MeasureBase: boundmeasure, bindkernel, combinedmeasures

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

# Binds have the shapes of their primary and secondary variates, combined
# like the variates. They only have a fixed shape if the shape of the
# secondary measure doesn't depend on the primary variate, this is checked
# at the test value and at a random draw of the primary measure:
function ValueShapes.varshape(μ::Bind)
    _combined_shape(_bind_combinator(μ), varshape(boundmeasure(μ)), _secondary_shape(μ))
end

function _secondary_shape(μ::Bind)
    α = boundmeasure(μ)
    vs = varshape(_secondary_measure(μ, testvalue(α)))
    vs == varshape(_secondary_measure(μ, rand(Xoshiro(0), α))) ||
        throw(ArgumentError("Bind has no fixed variate shape, the shape of its secondary measure depends on the primary variate"))
    return vs
end

_bind_combinator(μ::Bind) = MeasureBase.valuecombinator(μ)
_secondary_measure(μ::Bind, a) = MeasureBase.kernelmeasure(bindkernel(μ), a)

_combined_shape(::typeof(MeasureBase.secondarg), ::AbstractValueShape, vs_b::AbstractValueShape) = vs_b
_combined_shape(::typeof(merge), vs_a::NamedTupleShape, vs_b::NamedTupleShape) = merge(vs_a, vs_b)
_combined_shape(::typeof(vcat), vs_a::AbstractValueShape, vs_b::AbstractValueShape) =
    ArrayShape{Real}(_vcat_length(vs_a) + _vcat_length(vs_b))
function _combined_shape(f_c, ::AbstractValueShape, ::AbstractValueShape)
    throw(ArgumentError("Variate shapes of values combined via $f_c are not supported"))
end

_vcat_length(::ScalarShape{<:Real}) = 1
_vcat_length(vs::ArrayShape{<:Real,1}) = totalndof(vs)
# Constants take up space in the combined vector like free components:
_vcat_length(::ConstValueShape{<:Real}) = 1
_vcat_length(vs::ConstValueShape{<:AbstractVector{<:Real}}) = length(vs.value)

# Named tuples merged from two measures that don't form a product:
function ValueShapes.varshape(μ::CombinedMeasure{typeof(merge)})
    α, β = combinedmeasures(μ)
    _combined_shape(merge, varshape(α), varshape(β))
end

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

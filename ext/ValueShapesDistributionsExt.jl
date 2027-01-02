# This file is a part of ValueShapes.jl, licensed under the MIT License (MIT).

module ValueShapesDistributionsExt

using ValueShapes
using Distributions
using FillArrays: Fill

ValueShapes.varshape(::Distribution{Univariate}) = ScalarShape{Real}()
ValueShapes.varshape(d::Distribution{<:ArrayLikeVariate}) = ArrayShape{Real}(size(d)...)

# ToDo: Use `reshape(d, 1)` when the result of `reshape(::UnivariateDistribution, 1)`
# becomes fully functional in Distributions:
ValueShapes.unshaped(d::UnivariateDistribution) = product_distribution(Fill(d, 1))
ValueShapes.unshaped(d::Distribution{Multivariate}) = d
ValueShapes.unshaped(d::Distribution{<:ArrayLikeVariate}) = reshape(d, length(d))

end # module

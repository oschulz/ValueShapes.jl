# This file is a part of ValueShapes.jl, licensed under the MIT License (MIT).

using ValueShapes
using Test

using Distributions
using LinearAlgebra
using Random: Xoshiro
using FunctionChains: fchain
using InverseFunctions: inverse
using OneTwoMany: firstarg, secondarg
using Static: static
using MeasureBase
using MeasureBase: StdNormal, StdUniform, Dirac, asmeasure, productmeasure, testvalue, pushfwd, transport_to, mbind, mcombine, restrict
using MeasureBase: mspace_flatsize

@testset "MeasureBase extension" begin
    @testset "varshape" begin
        @test varshape(asmeasure(Normal())) == ScalarShape{Real}()
        @test varshape(asmeasure(MvNormal(zeros(2), Matrix(I, 2, 2)))) == ArrayShape{Real}(2)
        @test varshape(StdNormal()^3) == ArrayShape{Real}(3)
        @test varshape(StdNormal()^(2, 3)) == ArrayShape{Real}(2, 3)
        @test varshape(StdNormal()^static(3)) == ArrayShape{Real}(3)
        @test varshape(StdNormal()^(static(2), static(3))) == ArrayShape{Real}(2, 3)
        @test varshape(productmeasure([asmeasure(Normal(μ, 1.0)) for μ in 1:3])) == ArrayShape{Real}(3)
        @test varshape(Dirac(4.2)) == ConstValueShape(4.2)
        @test varshape(weightedmeasure(0.3, StdUniform()^2)) == ArrayShape{Real}(2)
        normalized = MeasureBase.normalize(productmeasure((a = weightedmeasure(log(2.0), StdNormal()), c = Dirac(3.0))))
        @test varshape(normalized) == NamedTupleShape(a = ScalarShape{Real}(), c = ConstValueShape(3.0))
        @test totalndof(varshape(normalized)) == 1
        μ = productmeasure((a = asmeasure(Normal()), b = StdUniform()^2, c = Dirac(1.5)))
        @test varshape(μ) == NamedTupleShape(a = ScalarShape{Real}(), b = ArrayShape{Real}(2), c = ConstValueShape(1.5))
        @test totalndof(varshape(μ)) == 3
        @test varshape(mintegrate_exp(x -> 0.0, μ)) == varshape(μ)
        # Restrictions have the shape of the restricted measure:
        @test varshape(restrict(x -> x.a > 0, μ)) == varshape(μ)
        @test varshape(restrict(x -> x.a > 0.5, pushfwd(varshape(μ), StdUniform()^3))) == varshape(μ)
        @test varshape(productmeasure((p = restrict(x -> x.a > 0, μ), q = StdUniform()))) ==
              NamedTupleShape(p = varshape(μ), q = ScalarShape{Real}())
        @test varshape(restrict(x -> x[1] > 0, StdNormal()^3)) == ArrayShape{Real}(3)
        # Named tuples of constants keep their structure:
        @test varshape(Dirac((c = 2.0, d = (e = [1, 2],)))) ==
              NamedTupleShape(c = ConstValueShape(2.0), d = NamedTupleShape(e = ConstValueShape([1, 2])))
        @test varshape(productmeasure((c = Dirac(2.0),))) == NamedTupleShape(c = ConstValueShape(2.0))
        @test isempty(MeasureBase.atomof(unshaped(Dirac((c = 2.0, tag = :red)))))
        # Arrays of arrays and arrays of named tuples have no shape:
        @test varshape(StdNormal()^0) == ArrayShape{Real}(0)
        @test_throws ArgumentError varshape((StdNormal()^2)^3)
        @test_throws ArgumentError varshape((StdNormal()^2)^0)
        @test_throws ArgumentError varshape((StdNormal()^static(2))^static(3))
        @test_throws ArgumentError varshape(productmeasure([StdNormal()^2, StdNormal()^2]))
        @test_throws ArgumentError varshape(productmeasure((a = StdNormal(),))^3)
        @test_throws ArgumentError varshape(pushfwd(x -> fill((a = x[1],), 2), StdNormal()^2))
        # Arrays of complex numbers have one:
        @test varshape(pushfwd(x -> (z = ComplexF64[x],), StdNormal())) == NamedTupleShape(z = ArrayShape{ComplexF64}(1))
    end

    @testset "combined measures" begin
        # Measures that mcombine can't merge into a product are combined like their variates:
        U = StdUniform()
        α = productmeasure((a = U, c = Dirac(2.0)))
        β = weightedmeasure(0.2, productmeasure((b = StdNormal()^2,)))
        μ = mcombine(merge, α, β)
        @test varshape(μ) == NamedTupleShape(a = ScalarShape{Real}(), c = ConstValueShape(2.0), b = ArrayShape{Real}(2))
        @test getdof(μ) == totalndof(varshape(μ)) == 3
        @test varshape(mcombine(merge, α, restrict(x -> x.b > 0, productmeasure((b = StdNormal(),))))) ==
              NamedTupleShape(a = ScalarShape{Real}(), c = ConstValueShape(2.0), b = ScalarShape{Real}())
        mvn = asmeasure(MvNormal(zeros(2), Matrix(1.0I, 2, 2)))
        @test varshape(mcombine(vcat, U^2, mvn)) == ArrayShape{Real}(4)
        @test varshape(mcombine(vcat, U, mvn)) == ArrayShape{Real}(3)
        x = rand(Xoshiro(1), μ)
        @test varshape(μ)(unshaped(x, varshape(μ))) == x
        # Measures that keep only one of the two variates have its shape, the
        # other one doesn't need to have a shape:
        ρ = restrict(>(0), StdNormal())
        @test varshape(mcombine(firstarg, α, productmeasure((ρ, ρ)))) == varshape(α)
        @test varshape(mcombine(secondarg, productmeasure((ρ, ρ)), α)) == varshape(α)
        # Named tuples of constants merge like other named tuples:
        @test varshape(mcombine(merge, α, productmeasure((d = Dirac(0.5),)))) ==
              NamedTupleShape(a = ScalarShape{Real}(), c = ConstValueShape(2.0), d = ConstValueShape(0.5))
    end

    @testset "binds" begin
        U = StdUniform()
        f_β(a) = productmeasure((b = U^2, d = Dirac(2.0)))
        μ = mbind(f_β, productmeasure((a = U, c = Dirac(1.5))), merge)
        vs_μ = NamedTupleShape(a = ScalarShape{Real}(), c = ConstValueShape(1.5), b = ArrayShape{Real}(2), d = ConstValueShape(2.0))
        @test varshape(μ) == vs_μ
        @test totalndof(varshape(μ)) == 3
        # Nested binds, as primary and as secondary measure, and binds in products:
        vs_e = NamedTupleShape(e = ScalarShape{Real}(), g = ConstValueShape(0.1))
        @test varshape(mbind(a -> productmeasure((e = U, g = Dirac(0.1))), μ, merge)) == merge(vs_μ, vs_e)
        @test varshape(mbind(a -> μ, productmeasure((e = U, g = Dirac(0.1))), merge)) == merge(vs_e, vs_μ)
        @test varshape(productmeasure((p = U, q = μ))) == NamedTupleShape(p = ScalarShape{Real}(), q = vs_μ)
        @test varshape(mbind(a -> U^2, U^1, vcat)) == ArrayShape{Real}(3)
        @test varshape(mbind(a -> U^2, U, vcat)) == ArrayShape{Real}(3)
        # An array can't mark single elements as constant:
        @test varshape(mbind(a -> Dirac(2.0), U, vcat)) == ArrayShape{Real}(2)
        @test varshape(mbind(a -> Dirac([2.0, 3.0]), U^2, vcat)) == ArrayShape{Real}(4)
        @test varshape(mbind(f_β, U)) == varshape(f_β(0.5))
        @test varshape(mbind(a -> productmeasure((d = Dirac(0.5),)), productmeasure((a = U,)), merge)) ==
              NamedTupleShape(a = ScalarShape{Real}(), d = ConstValueShape(0.5))
        # vcat flattens arrays and named tuples:
        flattening = (
            mbind(a -> StdNormal()^(2, 2), U, vcat),
            mbind(a -> productmeasure((b = U, d = Dirac(2.0))), U^2, vcat),
            mbind(a -> U^2, productmeasure((b = U, d = Dirac([2.0 3.0]), e = productmeasure((g = U^2,)))), vcat),
            mbind(a -> U^length(a), (U^2)^3, vcat),
            mbind(a -> Dirac((b = a,)), U, vcat),
        )
        @testset "vcat $i" for (i, μ_v) in enumerate(flattening)
            @test varshape(μ_v) == ArrayShape{Real}(length(rand(Xoshiro(1), μ_v)))
        end
        # The parts only need to have a shape, not a test value:
        @test varshape(mbind(a -> restrict(>(0), StdNormal()), U, vcat)) == ArrayShape{Real}(2)
        # Binds that keep only one of the two variates have its shape, the
        # other one doesn't need to have a shape:
        tuples = productmeasure((U, U))
        @test varshape(mbind(a -> U^2, tuples)) == ArrayShape{Real}(2)
        @test varshape(mbind(a -> tuples, U^2, firstarg)) == ArrayShape{Real}(2)
        # Binds with value-dependent secondary shapes have no fixed shape:
        counts = asmeasure(Poisson(1000.0))
        @test_throws ArgumentError varshape(mbind(n -> StdNormal()^n, counts))
        @test_throws ArgumentError varshape(mbind(n -> StdNormal()^n, counts, vcat))
        # MeasureBase turns binds of point masses into combined measures:
        @test_throws ArgumentError varshape(mbind(a -> mbind(n -> StdNormal()^n, counts), Dirac(0.0), vcat))
        @test_throws ArgumentError varshape(mbind(a -> productmeasure((b = Dirac(a.a),)), productmeasure((a = U,)), merge))
        @test_throws ArgumentError varshape(mbind(a -> U, U, tuple))
        # Merged named tuples must not share names:
        @test_throws ArgumentError varshape(mbind(a -> Dirac((a = 2.0,)), productmeasure((a = U,)), merge))
    end

    @testset "flat layout" begin
        U = StdUniform()
        bnd = mbind(a -> productmeasure((b = U^2, d = Dirac(2.0))), productmeasure((a = U, c = Dirac(1.5))), merge)
        hand_built = [
            productmeasure((a = U, c = Dirac(1.5), b = U^(2, 2))) =>
                ((a = 0.1, c = 1.5, b = [0.2 0.4; 0.3 0.5]), [0.1, 0.2, 0.3, 0.4, 0.5]),
            productmeasure((a = productmeasure((x = U, y = Dirac(2.0), z = U^2)), b = U)) =>
                ((a = (x = 0.1, y = 2.0, z = [0.2, 0.3]), b = 0.4), [0.1, 0.2, 0.3, 0.4]),
            bnd => ((a = 0.1, c = 1.5, b = [0.2, 0.3], d = 2.0), [0.1, 0.2, 0.3]),
            productmeasure((p = U, q = bnd)) =>
                ((p = 0.7, q = (a = 0.1, c = 1.5, b = [0.2, 0.3], d = 2.0)), [0.7, 0.1, 0.2, 0.3]),
        ]
        @testset "$(nameof(typeof(μ)))" for (μ, (x, x_flat)) in hand_built
            @test unshaped(x, varshape(μ)) == x_flat
        end

        # Transports between standard uniforms are identities, so for measures
        # built from them, the transport to a standard uniform exposes
        # MeasureBase's flat layout:
        measures = [
            productmeasure((a = U, b = U)), U^3, U^(2, 3), U^static(3), U^(static(2), static(2)),
            first.(hand_built)..., mbind(a -> productmeasure((e = U^2,)), bnd, merge), mbind(a -> U^2, U^1, vcat),
        ]
        @testset "$(nameof(typeof(μ)))" for μ in measures
            vs = varshape(μ)
            x = rand(Xoshiro(1), μ)
            x_flat = unshaped(x, vs)
            @test getdof(μ) isa MeasureBase.NoDOF || getdof(μ) == totalndof(vs)
            f = transport_to(U^totalndof(vs), μ)
            @test f(x) ≈ x_flat
            @test unshaped(inverse(f)(x_flat), vs) ≈ x_flat
            @test vs(x_flat) == x
        end
    end

    @testset "unshaped measures" begin
        μ = productmeasure((a = asmeasure(Normal(0.5, 2.0)), b = StdUniform()^2, c = Dirac(1.5)))
        x = (a = 0.4, b = [0.2, 0.7], c = 1.5)
        xf = unshaped(x, varshape(μ))
        @test xf == [0.4, 0.2, 0.7]
        @test logdensityof(unshaped(μ), xf) ≈ logdensityof(μ, x)
        @test unshaped(StdNormal()^3) === StdNormal()^3
        @test logdensityof(unshaped(asmeasure(Normal(0.5, 2.0))), [0.4]) ≈ logpdf(Normal(0.5, 2.0), 0.4)
        @test varshape(unshaped(μ)) == ArrayShape{Real}(3)
        @test logdensityof(varshape(μ)(unshaped(μ)), x) ≈ logdensityof(μ, x)
        # MeasureBase chains the transforms of nested pushforwards, the outermost one sets the shape:
        @test varshape(varshape(μ)(unshaped(μ))) == varshape(μ)
        @test varshape(unshaped(varshape(μ)(StdNormal()^3))) == ArrayShape{Real}(3)
        @test unshaped(μ, varshape(μ)) == unshaped(μ)
        @test_throws ArgumentError unshaped(μ, ArrayShape{Real}(2))
        @test resultshape(transport_to(μ, StdNormal()^3), ArrayShape{Real}(3)) == varshape(μ)
        @test varshape(pushfwd(x -> 2 .* x, StdNormal()^2)) == ArrayShape{Real}(2)
        @test varshape(pushfwd(fchain(), StdNormal()^2)) == ArrayShape{Real}(2)
        @test varshape(pushfwd(fchain(x -> 2 .* x for _ in Iterators.take(1:3, 2)), StdNormal()^2)) == ArrayShape{Real}(2)
        # Pushforwards by transports have the shape of the transport target:
        @test varshape(pushfwd(transport_to(μ, StdNormal()^3), StdNormal()^3)) == varshape(μ)
        @test varshape(pushfwd(fchain(identity, fchain(identity, transport_to(μ, StdNormal()^3))), StdNormal()^3)) == varshape(μ)

        # Flat and shaped measures declare the size of their variates, so
        # their origin doesn't need to have a test value:
        ρ = restrict(x -> x.a > 0, μ)
        @test Tuple(mspace_flatsize(unshaped(ρ))) == (3,)
        @test varshape(unshaped(ρ)) == ArrayShape{Real}(3)
        ρ_flat = restrict(x -> x[1] > 0, StdNormal()^3)
        @test Tuple(mspace_flatsize(ArrayShape{Real}(1, 3)(ρ_flat))) == (1, 3)
        @test Tuple(mspace_flatsize(ScalarShape{Real}()(restrict(x -> x[1] > 0, StdNormal()^1)))) == ()

        # Shapes that return `ShapedAsNT`. Variates keep the constants of
        # the shape, whatever their precision:
        vs_snt = NamedTupleShape(ShapedAsNT, a = ScalarShape{Real}(), b = ArrayShape{Real}(2), c = ConstValueShape(0.1))
        ν = vs_snt(StdNormal()^3)
        x_snt = MeasureBase.convert_realtype(Float32, vs_snt([0.5, 1.5, 2.5]))
        @test x_snt isa ShapedAsNT
        @test unshaped(x_snt) isa Vector{Float32}
        @test unshaped(x_snt) == [0.5, 1.5, 2.5]
        @test valshape(x_snt) == vs_snt
        @test x_snt.c === 0.1
        x_rand = rand(Xoshiro(1), Float32, ν)
        @test unshaped(x_rand) isa Vector{Float32}
        @test logdensityof(ν, x_rand) ≈ logdensityof(StdNormal()^3, unshaped(x_rand))
    end

    @testset "distributions as measures" begin
        # Measures that wrap distributions have the shape of the distribution,
        # constants in products of them have no degrees of freedom:
        dists = (
            Normal(0.3, 1.2), Poisson(4.0), MvNormal([0.1, 0.2], [1.0 0.2; 0.2 1.0]), Dirichlet([1.0, 2.0, 3.0]),
            MatrixNormal(zeros(2, 3), [2.0 0.5; 0.5 1.0], Matrix(1.0I, 3, 3)), product_distribution([Exponential(1.3), Normal()]),
        )
        @testset "$(nameof(typeof(d)))" for d in dists
            @test varshape(asmeasure(d)) == varshape(d)
        end
        μ = productmeasure((a = asmeasure(Normal(0.3, 1.2)), b = asmeasure(MvNormal([0.1, 0.2], [1.0 0.2; 0.2 1.0])), c = Dirac(2.5)))
        nested = productmeasure((a = μ, b = asmeasure(Exponential(1.3))))
        vs_μ = NamedTupleShape(a = ScalarShape{Real}(), b = ArrayShape{Real}(2), c = ConstValueShape(2.5))
        @test varshape(nested) == NamedTupleShape(a = vs_μ, b = ScalarShape{Real}())
        @test getdof(nested) == totalndof(varshape(nested)) == 4
        x = (a = (a = 0.4, b = [0.5, -0.2], c = 2.5), b = 0.7)
        @test logdensityof(unshaped(nested), unshaped(x, varshape(nested))) ≈ logdensityof(nested, x)
        @test logdensityof(ArrayShape{Real}(2, 2)(asmeasure(MvNormal(zeros(4), Matrix(1.0I, 4, 4)))), [0.1 0.2; 0.3 0.4]) ≈
              logpdf(MvNormal(zeros(4), Matrix(1.0I, 4, 4)), [0.1, 0.3, 0.2, 0.4])
    end
end

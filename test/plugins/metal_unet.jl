# 3D UNet building-block and end-to-end tests for the Metal PJRT backend.
#
# Every forward test compares Metal execution against plain-CPU Lux; the
# training test checks that a compiled Enzyme-reverse + Adam step runs and
# decreases the loss. Spatial dims are deliberately non-cubic (16x24x32) to
# exercise layout permutations (the historical conv-after-concat "L7" bug).

using Reactant, Enzyme, Lux, Optimisers, Random, Test, Metal

Metal.functional() || (println("SKIP: Metal not functional"); exit(0))

original_backend = Reactant.XLA.default_backend()
Reactant.set_default_backend("metal")

const RNG = Random.MersenneTwister(0)

"""Max abs deviation of the Metal forward pass vs plain-CPU Lux."""
function forward_maxerr(model, x)
    ps, st = Lux.setup(RNG, model)
    st = Lux.testmode(st)
    ref = first(model(x, ps, st))
    y = first(
        @jit model(Reactant.to_rarray(x), Reactant.to_rarray(ps), Reactant.to_rarray(st))
    )
    return maximum(abs.(Array(y) .- ref))
end
compare_forward(model, x; atol=1.0f-4) = forward_maxerr(model, x) < atol

const X4 = randn(RNG, Float32, 16, 24, 32, 4, 2)  # W H D C N, non-cubic

@testset "UNet blocks (3D, non-cubic)" begin
    @test forward_maxerr(Conv((3, 3, 3), 4 => 8, gelu; pad=SamePad()), X4) < 1.0f-4
    @test forward_maxerr(
        Chain(Conv((3, 3, 3), 4 => 8; pad=SamePad()), GroupNorm(8, 4), x -> gelu.(x)), X4
    ) < 1.0f-4
    @test forward_maxerr(
        Chain(Conv((3, 3, 3), 4 => 8, relu; pad=SamePad()), MaxPool((2, 2, 2))), X4
    ) < 1.0f-4
    @test forward_maxerr(
        Chain(Conv((3, 3, 3), 4 => 8, relu; pad=SamePad()), MeanPool((2, 2, 2))), X4
    ) < 1.0f-4
    @test forward_maxerr(Conv((3, 3, 3), 4 => 8, relu; pad=SamePad(), stride=2), X4) <
        1.0f-4
    @test forward_maxerr(ConvTranspose((2, 2, 2), 4 => 8; stride=2), X4) < 1.0f-4
    @test forward_maxerr(Upsample(:nearest; scale=2), X4) < 1.0f-4
    @test forward_maxerr(Upsample(:trilinear; scale=2), X4) < 1.0f-4
end

# Skip connection: strided down -> transposed-conv up -> concat with input -> conv.
# This is the exact conv-after-concat pattern that broke on non-square dims (L7).
struct SkipBlock{D,U,C} <: Lux.AbstractLuxContainerLayer{(:down, :up, :conv)}
    down::D
    up::U
    conv::C
end
function (m::SkipBlock)(x, ps, st)
    d, st_d = m.down(x, ps.down, st.down)
    u, st_u = m.up(d, ps.up, st.up)
    y = cat(u, x; dims=4)
    c, st_c = m.conv(y, ps.conv, st.conv)
    return c, (; down=st_d, up=st_u, conv=st_c)
end

@testset "Skip connection (concat -> conv, non-cubic)" begin
    skip = SkipBlock(
        Conv((3, 3, 3), 4 => 8, relu; pad=SamePad(), stride=2),
        ConvTranspose((2, 2, 2), 8 => 4; stride=2),
        Conv((3, 3, 3), 8 => 4, relu; pad=SamePad()),
    )
    @test compare_forward(skip, X4)
end

# Full 2-level 3D UNet: gelu + GroupNorm + MaxPool down + ConvTranspose up +
# concat skips.
function unet_block(cin, cout; groups=4)
    return Chain(
        Conv((3, 3, 3), cin => cout; pad=SamePad()),
        GroupNorm(cout, groups),
        x -> gelu.(x),
        Conv((3, 3, 3), cout => cout; pad=SamePad()),
        GroupNorm(cout, groups),
        x -> gelu.(x),
    )
end
struct UNet3D{E1,E2,B,U2,D2,U1,D1,O} <:
       Lux.AbstractLuxContainerLayer{(:enc1, :enc2, :bott, :up2, :dec2, :up1, :dec1, :out)}
    enc1::E1
    enc2::E2
    bott::B
    up2::U2
    dec2::D2
    up1::U1
    dec1::D1
    out::O
end
function UNet3D(; cin=1, cout=2, c=8)
    return UNet3D(
        unet_block(cin, c),
        unet_block(c, 2c),
        unet_block(2c, 4c),
        ConvTranspose((2, 2, 2), 4c => 2c; stride=2),
        unet_block(4c, 2c),
        ConvTranspose((2, 2, 2), 2c => c; stride=2),
        unet_block(2c, c),
        Conv((1, 1, 1), c => cout),
    )
end
const POOL3 = MaxPool((2, 2, 2))
pool3(x) = first(POOL3(x, NamedTuple(), NamedTuple()))
function (m::UNet3D)(x, ps, st)
    e1, st1 = m.enc1(x, ps.enc1, st.enc1)
    e2, st2 = m.enc2(pool3(e1), ps.enc2, st.enc2)
    b, stb = m.bott(pool3(e2), ps.bott, st.bott)
    u2, stu2 = m.up2(b, ps.up2, st.up2)
    d2, std2 = m.dec2(cat(u2, e2; dims=4), ps.dec2, st.dec2)
    u1, stu1 = m.up1(d2, ps.up1, st.up1)
    d1, std1 = m.dec1(cat(u1, e1; dims=4), ps.dec1, st.dec1)
    y, sto = m.out(d1, ps.out, st.out)
    return y,
    (; enc1=st1, enc2=st2, bott=stb, up2=stu2, dec2=std2, up1=stu1, dec1=std1, out=sto)
end

function unet_mse(m, x, ps, st, y)
    ŷ, _ = m(x, ps, st)
    return sum(abs2, ŷ .- y) / length(y)
end

function unet_grad(m, x, ps, st, y)
    dps = Enzyme.make_zero(ps)
    Enzyme.autodiff(
        Enzyme.Reverse,
        unet_mse,
        Enzyme.Active,
        Enzyme.Const(m),
        Enzyme.Const(x),
        Enzyme.Duplicated(ps, dps),
        Enzyme.Const(st),
        Enzyme.Const(y),
    )
    return dps
end

@testset "UNet3D end-to-end" begin
    unet = UNet3D()
    ps, st = Lux.setup(RNG, unet)
    x = randn(RNG, Float32, 16, 24, 32, 1, 2)
    y = randn(RNG, Float32, 16, 24, 32, 2, 2)

    ref = first(unet(x, ps, st))
    x_ra, y_ra = Reactant.to_rarray(x), Reactant.to_rarray(y)
    ps_ra, st_ra = Reactant.to_rarray(ps), Reactant.to_rarray(st)

    @testset "forward" begin
        out = first(@jit unet(x_ra, ps_ra, st_ra))
        @test maximum(abs.(Array(out) .- ref)) < 1.0f-3
    end

    @testset "gradient matches CPU Enzyme" begin
        dps_ref = unet_grad(unet, x, ps, st, y)
        dps = @jit unet_grad(unet, x_ra, ps_ra, st_ra, y_ra)
        # Spot-check a few leaves end to end
        @test Array(dps.out.weight) ≈ dps_ref.out.weight atol = 1.0f-3
        @test Array(dps.enc1.layer_1.weight) ≈ dps_ref.enc1.layer_1.weight atol = 1.0f-3
    end

    # Real training loop A/B: the identical loop (same init params, same data,
    # Enzyme reverse + optimizer via Lux.Training) runs on the Reactant CPU
    # backend and on Metal; per-step losses and final parameters must agree.
    # Adam/AdamW exercise 64-bit scalar optimizer state (β^t) crossing the
    # plugin boundary; SGD exercises the stateless path.
    function run_training(backend, opt)
        Reactant.set_default_backend(backend)
        xb, yb = Reactant.to_rarray(x), Reactant.to_rarray(y)
        psb, stb = Reactant.to_rarray(ps), Reactant.to_rarray(st)
        ts = Lux.Training.TrainState(unet, psb, stb, opt)
        losses = Float32[]
        for _ in 1:3
            _, loss, _, ts = Lux.Training.single_train_step!(
                Lux.AutoEnzyme(), Lux.MSELoss(), (xb, yb), ts
            )
            push!(losses, Float32(loss))
        end
        final_w = Array(ts.parameters.out.weight)
        return losses, final_w
    end

    @testset "$name training loop matches CPU backend" for (name, opt) in [
        ("Descent", Optimisers.Descent(1.0f-2)),
        ("Adam", Optimisers.Adam(1.0f-3)),
        ("AdamW", Optimisers.AdamW(1.0f-3)),
    ]
        cpu_losses, cpu_w = run_training("cpu", opt)
        metal_losses, metal_w = run_training("metal", opt)
        @test metal_losses[end] < metal_losses[1]
        # Losses are f32 sums over ~100k elements; accumulation order differs
        # between backends, so a few 1e-3 relative is benign (real translation
        # bugs have historically been orders of magnitude, not 0.x%).
        @test all(isapprox.(metal_losses, cpu_losses; rtol=5.0f-3))
        @test metal_w ≈ cpu_w atol = 1.0f-3
    end
end

Reactant.set_default_backend(original_backend)

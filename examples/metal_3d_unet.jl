# ============================================================================
# 3D UNet — Lux + Reactant on Apple Silicon (Metal GPU)
# MolloiLab fork: https://github.com/MolloiLab/Reactant.jl  (molloilab-3dunet)
# ============================================================================

using Lux, Reactant, Enzyme, Optimisers, Random, Metal, Statistics

Reactant.set_default_backend("metal")

# ----------------------------------------------------------------------------
# Building block: Conv → GroupNorm → gelu, twice (nnU-Net style, bias-free
# convs since the norm has its own affine).
# ----------------------------------------------------------------------------
function conv_block(cin::Int, cout::Int; groups::Int=min(8, cout))
    @assert cout % groups == 0 "channels ($cout) must divide groups ($groups)"
    return @compact(
        conv1=Conv((3, 3, 3), cin => cout; pad=SamePad(), use_bias=false),
        norm1=GroupNorm(cout, groups),
        conv2=Conv((3, 3, 3), cout => cout; pad=SamePad(), use_bias=false),
        norm2=GroupNorm(cout, groups),
    ) do x
        x = gelu.(norm1(conv1(x)))
        @return gelu.(norm2(conv2(x)))
    end
end

# ----------------------------------------------------------------------------
# UNet3D: encoder/decoder with MaxPool down, ConvTranspose up, concat skips.
# Input:  (W, H, D, in_channels, batch) — W/H/D each divisible by 2^depth.
# Output: (W, H, D, out_channels, batch) — raw logits/values (no final act).
# ----------------------------------------------------------------------------
function UNet3D(; in_channels::Int=1, out_channels::Int=2, depth::Int=3,
                base_channels::Int=16)
    chs = [base_channels * 2^(i - 1) for i in 1:(depth + 1)]  # e.g. 16,32,64,128
    return @compact(
        encoders=[conv_block(i == 1 ? in_channels : chs[i - 1], chs[i]) for i in 1:depth],
        pool=MaxPool((2, 2, 2)),
        bottleneck=conv_block(chs[depth], chs[depth + 1]),
        ups=[ConvTranspose((2, 2, 2), chs[i + 1] => chs[i]; stride=2) for i in 1:depth],
        decoders=[conv_block(2 * chs[i], chs[i]) for i in 1:depth],
        head=Conv((1, 1, 1), chs[1] => out_channels),
    ) do x
        skips = ()
        for i in 1:depth
            x = encoders[i](x)
            skips = (skips..., x)
            x = pool(x)
        end
        x = bottleneck(x)
        for i in depth:-1:1
            x = ups[i](x)
            x = cat(x, skips[i]; dims=4)   # channel-dim skip connection
            x = decoders[i](x)
        end
        @return head(x)
    end
end

# ----------------------------------------------------------------------------
# Training demo — synthetic data; swap in your DataLoader.
# Everything must be Float32 (Metal/MPS has no Float64 compute).
# ----------------------------------------------------------------------------
function main(; steps=5)
    rng = Random.MersenneTwister(42)

    model = UNet3D(; in_channels=1, out_channels=2, depth=3, base_channels=16)
    ps, st = Lux.setup(rng, model)

    # Non-cubic on purpose — any W/H/D divisible by 2^depth works.
    x = randn(rng, Float32, 32, 48, 64, 1, 2)
    y = randn(rng, Float32, 32, 48, 64, 2, 2)

    x_ra = Reactant.to_rarray(x)
    y_ra = Reactant.to_rarray(y)
    ps_ra = Reactant.to_rarray(ps)
    st_ra = Reactant.to_rarray(st)

    train_state = Lux.Training.TrainState(model, ps_ra, st_ra, Optimisers.AdamW(3.0f-4))

    println("compiling + training (first step includes compilation)...")
    for step in 1:steps
        _, loss, _, train_state = Lux.Training.single_train_step!(
            Lux.AutoEnzyme(), Lux.MSELoss(), (x_ra, y_ra), train_state
        )
        println("step $step  loss = ", Float32(loss))
    end
    return train_state
end

ts = main()
println("TRAINED OK")

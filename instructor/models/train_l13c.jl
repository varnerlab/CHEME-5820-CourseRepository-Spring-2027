# instructor/models/train_l13c.jl
#
# Trains the S4 language model of the L13c example on Tiny Shakespeare with the training loop of the
# L13b NanoGPT lab, then scores the S4 model and the saved NanoGPT on the same validation windows:
#   julia --gcthreads=8 --startup-file=no --project=. instructor/models/train_l13c.jl
# The run takes about 25 minutes on the instructor's machine. With one garbage collection thread,
# garbage collection takes three quarters of each step and the run takes about an hour.
# The checkpoint goes to weeks/week-13/L13c/data/, and the report to instructor/models/l13c-report.toml.
include(joinpath(@__DIR__, "..", "..", "Include.jl"))
using Random, Statistics, LinearAlgebra, Flux, JLD2, TOML, Printf

const L13B = normpath(joinpath(@__DIR__, "..", "..", "weeks", "week-13", "L13b"))
const L13C = normpath(joinpath(@__DIR__, "..", "..", "weeks", "week-13", "L13c"))

# the S4 language model of the L13c example -
include(joinpath(L13C, "src", "S4LanguageModel.jl"))
using .L13cS4LanguageModel

# the NanoGPT of the L13b lab, in its own module, because its file defines its own n_parameters(...) -
module L13bNanoGPT
using Flux, NNlib, Random
include(joinpath(Main.L13B, "src", "CausalAttention.jl"))
include(joinpath(Main.L13B, "src", "DecoderBlock.jl"))
include(joinpath(Main.L13B, "src", "NanoGPT.jl"))
export NanoGPT, nanogpt_loss
end
using .L13bNanoGPT

# the corpus, the vocabulary, and the sampler of the L13b lab -
include(joinpath(L13B, "src", "Shakespeare.jl"))

# the settings of the L13b lab -
const SEED = 42 # the weights and the batches
const D_MODEL = 64
const MODES = 32 # the complex modes of each channel of each state space layer
const N_LAYERS = 4
const CTX_LEN = 128
const D_FF = 4 * D_MODEL
const BATCHSIZE = 32
const N_EPOCHS = 20
const N_ITERS_PER_EPOCH = 500
const LR = 3.0f-3
const CHECKPOINT_PATH = joinpath(L13C, "data", "s4lm_d$(D_MODEL)_m$(MODES)_l$(N_LAYERS)_c$(CTX_LEN).jld2")

LinearAlgebra.BLAS.set_num_threads(4) # four BLAS threads are faster than the default for these small matrices

# the corpus and the 90/10 split of the L13b lab -
text = read(joinpath(L13B, "data", "input.txt"), String)
vocab = build_vocab(text)
ids = encode(text, vocab)
n_train = round(Int, 0.9 * length(ids))
train_ids = ids[1:n_train]
validation_ids = ids[(n_train + 1):end]

# the S4 language model, with the same seed for the weights as NanoGPT -
model = S4LanguageModel(vocab.vocab_size, D_MODEL, MODES, N_LAYERS, CTX_LEN; d_ff = D_FF, rng = Xoshiro(SEED))
@printf("S4 language model: %d parameters\n", n_parameters(model))

# the training loop of the L13b lab: 20 epochs of 500 Adam steps, a one-batch validation loss after each epoch -
batch_rng = Xoshiro(SEED) # the batches, as Random.seed!(42) gave NanoGPT
state = Flux.setup(Adam(LR), model)
train_history = Float32[]
val_history = Float32[]
start = time()
for epoch ∈ 1:N_EPOCHS
    epoch_losses = Float32[]
    for iteration ∈ 1:N_ITERS_PER_EPOCH
        (Xb, Yb) = sample_batch(train_ids, BATCHSIZE, CTX_LEN; rng = batch_rng)
        (loss, gradients) = Flux.withgradient(s4lm_loss, model, Xb, Yb)
        push!(epoch_losses, loss)
        Flux.update!(state, model, gradients[1])
    end
    push!(train_history, mean(epoch_losses))
    (Xv, Yv) = sample_batch(validation_ids, BATCHSIZE, CTX_LEN; rng = batch_rng)
    push!(val_history, s4lm_loss(model, Xv, Yv))
    @printf("epoch %2d  train loss %.4f  validation loss %.4f  %.1f minutes\n", epoch, train_history[end], val_history[end], (time() - start) / 60)
    flush(stdout)
end
minutes = (time() - start) / 60

# the checkpoint, with the fields of the NanoGPT checkpoint and the training time -
JLD2.jldsave(CHECKPOINT_PATH; model_state = Flux.state(model), train_history = train_history,
    val_history = val_history, minutes = minutes)

# both models on the same validation windows -
s4_loss = validation_loss(s4lm_loss, model, validation_ids, CTX_LEN)
nanogpt = NanoGPT(vocab.vocab_size, D_MODEL, 8, N_LAYERS, CTX_LEN; d_ff = D_FF)
Flux.loadmodel!(nanogpt, JLD2.load(joinpath(L13B, "data", "nanogpt_d64_h8_l4_c128.jld2"), "model_state"))
nanogpt_validation_loss = validation_loss(nanogpt_loss, nanogpt, validation_ids, CTX_LEN)
lower = "nanogpt"
if s4_loss < nanogpt_validation_loss
    lower = "s4"
end
@printf("validation loss over every window: S4 %.4f, NanoGPT %.4f; lower: %s\n", s4_loss, nanogpt_validation_loss, lower)

# the report, for the tests and for the L13c notebook -
report = Dict(
    "s4" => Dict("parameters" => n_parameters(model), "validation_loss" => s4_loss, "minutes" => round(minutes; digits = 1)),
    "nanogpt" => Dict("parameters" => sum(length, Flux.trainables(nanogpt)), "validation_loss" => nanogpt_validation_loss),
    "lower_validation_loss" => lower,
    "settings" => Dict("blas_threads" => 4, "gc_threads" => Threads.ngcthreads(), "julia_threads" => Threads.nthreads(),
        "seed" => SEED, "windows" => "windows of $(CTX_LEN + 1) characters that start every $(CTX_LEN) characters of the validation split"))
io = open(joinpath(@__DIR__, "l13c-report.toml"), "w")
TOML.print(io, report; sorted = true)
close(io)
println("LANGUAGE-MODEL-SAVED")

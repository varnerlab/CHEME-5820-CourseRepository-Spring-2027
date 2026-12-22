# L13c: the NanoGPT decoder that the example compares with the S4 language model.
#
# This file is supplied: you do not change it. The three files that it includes are copies of the
# files of the L13b lab. They live in their own module, because NanoGPT.jl defines a function named
# n_parameters(...), and S4LanguageModel.jl exports a function with the same name.
module L13cNanoGPT

using Flux # Dense, Chain, LayerNorm, and logitcrossentropy
using NNlib # softmax and batched_mul, for the causal attention layer
using Random # the random starting weights

# the type and the loss that the notebook calls -
export NanoGPT, nanogpt_loss;

include("CausalAttention.jl")
include("DecoderBlock.jl")
include("NanoGPT.jl")

end # module

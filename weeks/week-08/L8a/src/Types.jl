# ------------------------------------------------------------------------------------------------ #
# Types.jl
#
# The network type of the L8a example: a Flux chain of layers, wrapped in a struct so that
# Flux.@layer can mark its parameters as trainable.
# ------------------------------------------------------------------------------------------------ #

"""
    abstract type AbstractNeuralNetwork end

The family of neural network types in this meeting.
"""
abstract type AbstractNeuralNetwork end

"""
    MyFluxNeuralNetworkModel <: AbstractNeuralNetwork

A feedforward neural network.

### Fields
- `chain::Chain`: the layers of the network, built with `Chain(...)` from the Flux package.
"""
struct MyFluxNeuralNetworkModel <: AbstractNeuralNetwork
    chain::Chain; # holds the model chain
end

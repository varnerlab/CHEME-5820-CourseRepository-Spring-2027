module L6dCheckIn

using LinearAlgebra
using Random
using VLDataScienceMachineLearningPackage: checkin_case

export checkin_number

"""
    checkin_number(session_code::Integer) -> Float64

Compute the L6d check-in number: the lowest energy over the 8 states of a 3-node Boltzmann machine.
The session code seeds the random number generator with `checkin_case(session_code, 10000)`, and
the function draws the weights `W` and the biases `b` with the rule of the lab's Task 1, so every
laptop prints the same number for the same session code. The energy of a state `s` is
`-(1/2)⋅sᵀ⋅W⋅s - bᵀ⋅s`, as in the lab's `energy(...)` function.

### Arguments
- `session_code::Integer`: the four-digit session code on the board, from `1000` to `9999`.

### Returns
- `Float64`: the number to type into the L6d check-in on Canvas, rounded to 4 decimals.

### Throws
- `ArgumentError`: when the session code is outside `1000` to `9999`, for example the placeholder `0`.
"""
function checkin_number(session_code::Integer)::Float64

    # seed the random number generator with the session code -
    Random.seed!(checkin_case(session_code, 10000))

    # draw the weights and biases with the rule of the lab's Task 1 -
    number_of_nodes = 3
    W = 2 * randn(number_of_nodes, number_of_nodes)
    b = randn(number_of_nodes)
    W = W - diagm(diag(W)) # no self connections
    W = (W + transpose(W)) / 2 # the edges are undirected, so wᵢⱼ = wⱼᵢ

    # find the lowest energy over the 8 states -
    lowest_energy = Inf
    for i ∈ 0:(2^number_of_nodes - 1)
        s = 2 .* reverse(digits(i, base = 2, pad = number_of_nodes)) .- 1 # the state, with entries -1 and 1
        energy = -(1 / 2) * dot(s, W * s) - dot(b, s)
        if energy < lowest_energy
            lowest_energy = energy
        end
    end

    # return the lowest energy -
    return round(lowest_energy; digits = 4)
end

end

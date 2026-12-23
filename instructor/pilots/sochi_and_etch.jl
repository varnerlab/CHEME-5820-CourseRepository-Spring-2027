# Instructor pilot for the reasoning proposal. All likelihoods and costs are hypothetical.
# Run from the repository root with julia --project=. instructor/pilots/sochi_and_etch.jl

module SochiAndEtch

# Reuse the decision rule from the calibration lab -
using Test  # check both applications against hand calculations
include(joinpath(@__DIR__, "..", "..", "weeks", "week-03", "L3d", "src", "Compute-solution.jl"))
using .L3dCalibration: minimum_expected_cost_decision

"""
    update(prior, likelihood)

Return the probability of the observed signal and the posterior probabilities of
the two states. The likelihood vector gives the probability of that signal in
each state, in the same order as the prior.
"""
function update(prior, likelihood)

    # Check the two-state probability model -
    length(prior) == length(likelihood) == 2 || throw(ArgumentError("Supply two states."))
    all(x -> 0 <= x <= 1, prior) && sum(prior) ≈ 1 || throw(ArgumentError("Invalid prior."))
    all(x -> 0 <= x <= 1, likelihood) || throw(ArgumentError("Invalid likelihood."))

    # Normalize the joint probabilities of the signal and each state -
    joint = prior .* likelihood
    probability = sum(joint)
    probability > 0 || throw(ArgumentError("The observed signal has zero probability."))
    return (probability = probability, posterior = joint ./ probability)
end

"""
    compare_calls(prior, positive, costs)

Compare the best action before a binary signal with the best action after
each result. Both results must be possible. Each cost row represents an action
and each column a state. The signal arrives before the decision at no cost.
"""
function compare_calls(prior, positive, costs)

    # Form one row per decision in the order prior, positive, negative -
    yes = update(prior, positive)
    no = update(prior, 1 .- positive)
    P = Matrix{Float64}(permutedims(hcat(prior, yes.posterior, no.posterior)))

    # Choose the least costly action in each row and compute its expected loss -
    actions = minimum_expected_cost_decision(P, Matrix{Float64}(costs))
    losses = [sum(P[i, :] .* costs[actions[i], :]) for i ∈ axes(P, 1)]

    # Average over both possible observations before valuing the signal -
    after = yes.probability * losses[2] + no.probability * losses[3]
    value = losses[1] - after
    return (; yes, no, actions, losses, after, value)
end

# Column one means intensifying rain or process drift. Column two means easing rain or a stable process -
prior = [0.25, 0.75]
positive = [0.80, 0.20] # probability of a positive signal in each state
race_costs = [0.0 12.0; 24.0 0.0] # seconds lost for pitting or staying out
etch_costs = [0.0 6000.0; 4000.0 0.0] # dollars lost for cleaning or running another lot when both are allowed

# Hold the evidence fixed and change only the consequences -
race = compare_calls(prior, positive, race_costs)
etch = compare_calls(prior, positive, etch_costs)

# A second wafer is conditionally independent of the first given the same process state -
repeat_wafer = compare_calls(etch.yes.posterior, positive, etch_costs)

# Show the recommendation before and after the observation -
println("Hypothetical decisions                     Before       Positive      Negative")
for (name, result, labels) ∈ (("Race", race, ["Pit", "Stay out"]), ("Etch", etch, ["Clean", "Run lot"]),
                              ("Etch after one positive", repeat_wafer, ["Clean", "Run lot"]))

    # Translate the common action indices into the terms of each application -
    calls = labels[result.actions]
    println(rpad(name, 43), rpad(calls[1], 13), rpad(calls[2], 14), calls[3])
end

# Report savings to the nearest cent, including the zero value of the first reading alone -
wafer_cents = round(Int, 100 * etch.value) # convert dollars to whole cents
repeat_cents = round(Int, 100 * repeat_wafer.value)
println("Event probability after a positive signal = ", round(100 * race.yes.posterior[1]; digits = 2), "%")
println("Expected time saved by the sector signal (s) = ", round(race.value; digits = 2))
println("Expected savings from one wafer alone (USD) = ", wafer_cents / 100)
println("Value of a second wafer after a positive first result (USD) = ", repeat_cents / 100)

# Verify the evidence, decisions, and values against the two branches of the decision tree -
@testset "Sochi and etching decisions" begin

    # The observations have the same probabilities in both examples -
    @test race.yes == etch.yes
    @test race.yes.probability ≈ 0.35
    @test race.yes.posterior ≈ [4/7, 3/7]
    @test race.no.posterior ≈ [1/13, 12/13]
    @test_throws ArgumentError update(prior, [0.0, 0.0])

    # The signal changes the race decision and leaves the one-wafer decision unchanged -
    @test race.actions == [2, 1, 2]
    @test race.losses ≈ [6, 36/7, 24/13]
    @test race.value ≈ 3
    @test etch.actions == [2, 2, 2]
    @test etch.after ≈ 1000
    @test isapprox(etch.value, 0; atol = 1e-9)

    # Only a second positive result makes cleaning preferable in the repeat test -
    @test repeat_wafer.yes.posterior[1] ≈ 16/19
    @test repeat_wafer.no.posterior ≈ prior
    @test repeat_wafer.actions == [2, 1, 2]
    @test repeat_wafer.value ≈ 46000/35
end

end

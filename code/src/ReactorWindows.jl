# Shared lab data. Each weekly bundle includes this file alongside the simulator.
module ReactorWindows

using VLDataScienceMachineLearningPackage: ChyllaHaaseReactor
using Random, Statistics

"""
    experiment(n; seed = 5820)

Simulate n independent polymer B batches. Each schedule delivers 25 to 50 kg in
6 to 16 ten-minute blocks after heat-up. Return the runs and schedules (kg/s),
the batch numbers since cleaning and the lot impurities. The last two arrays are
labels for evaluation. They never enter a sensor window.
"""
function experiment(n; seed = 5820)

    # Draw the lot, cleaning history and season independently of the pump program -
    rng = Xoshiro(seed)
    conditions = ChyllaHaaseReactor.sample_conditions(rng, n)
    batch = Int.(conditions[:, 2])
    impurity = conditions[:, 1]
    feeds = zeros(200, n) # one rate per minute

    # Vary the amount, duration and timing of the monomer feed -
    for i ∈ 1:n

        # Normalize a flat, rising or falling profile to the desired charge -
        charge = 25 + 25rand(rng) # kg
        blocks = rand(rng, 6:16)
        slope = rand(rng, (-1, 0, 1))
        weights = 1 .+ slope .* range(-0.9, 0.9; length = blocks)
        rates = weights .* (charge / (600 * sum(weights))) # kg/s for 600 seconds per block
        feeds[31:30 + 10blocks, i] = repeat(rates; inner = 10) # first feed at minute 30
    end

    # Retain the ten-second record, including time zero -
    runs = map(1:n) do i

        # Apply the original heat-up and cascade controllers -
        season = conditions[i, 3] == 1 ? :winter : :summer
        p = ChyllaHaaseReactor.build_parameters(; batch = batch[i], impurity = impurity[i], season)
        ChyllaHaaseReactor.simulate(p; feed_schedule = feeds[:, i], Δt_save = 1/6)
    end
    return (; runs, feeds, batch, impurity)
end

"""
    readings(run, first_minute, last_minute)

Return five rows of ten-second readings on the half-open interval [first_minute,
last_minute). The rows hold reactor, inlet and outlet temperatures (K), valve
position (%) and monomer feed (kg/s). All window boundaries are whole minutes.
"""
function readings(run, first_minute, last_minute)

    # Row one of the saved record is time zero -
    rows = (6first_minute + 1):6last_minute
    return permutedims(hcat(run.T[rows], run.jacket_inlet[rows], run.jacket_outlet[rows],
        run.valve[rows], run.feed[rows]))
end

end

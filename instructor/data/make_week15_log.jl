# Instructor-only script: writes the shift log entries of the L15c example. Students never run it.
#
# Each entry is one sentence about one topic of a polymerization reactor, at one of four levels, from
# very low (1) to very high (4). The heads of the example train on the entries with familiar wording.
# The entries with new wording use expressions that no familiar entry has, and are held out of head training.
#
# The script writes
#   weeks/week-15/L15c/data/log-entries.csv   one row per entry: entry, topic, level, wording
# and the notes that train the small NanoGPT reader go to the folder in the first argument:
#   notes.txt   one shift note per line, made of six familiar entries, one per topic
#
# Run from the repository root:
#   julia --startup-file=no --project=. instructor/data/make_week15_log.jl <folder>

include(joinpath(@__DIR__, "..", "..", "Include.jl"))
using CSV, DataFrames, Random

const TARGET = normpath(joinpath(@__DIR__, "..", "..", "weeks", "week-15", "L15c", "data", "log-entries.csv"))
const NUMBER_OF_NOTES = 6000 # the notes that train the NanoGPT reader

# Some of the familiar sentences combine a subject with a phrase for the level of the fact. There are four levels,
# from very low to very high -
const LEVEL_PHRASES = [
    ["is very low", "is far below normal", "is at the bottom of its usual range", "is much lower than usual", "is extremely low"],
    ["is a bit low", "is slightly below normal", "is in the lower part of its usual range", "is a little lower than usual", "is somewhat low"],
    ["is a bit high", "is slightly above normal", "is in the upper part of its usual range", "is a little higher than usual", "is somewhat high"],
    ["is very high", "is far above normal", "is at the top of its usual range", "is much higher than usual", "is extremely high"],
]

# Three descriptions per topic and two alternative descriptions used only for testing -
const TOPICS = [
    (name = "reactor temperature",
        subjects = ["The reactor temperature", "The batch temperature", "The temperature inside the vessel"],
        alternatives = ["The temperature of the reacting mixture", "The thermometer reading inside the tank"]),
    (name = "feed rate",
        subjects = ["The monomer feed rate", "The feed pump rate", "The monomer flow rate"],
        alternatives = ["The rate of addition of fresh monomer", "The flow through the dosing line"]),
    (name = "valve position",
        subjects = ["The valve position", "The valve setting", "The position of the split-range valve"],
        alternatives = ["The position of the valve stem", "The percentage shown on the actuator dial"]),
    (name = "viscosity",
        subjects = ["The batch viscosity", "The viscosity of the mixture", "The fluid viscosity"],
        alternatives = ["The resistance of the liquid to stirring", "The thickness of the mixture"]),
    (name = "reaction heat",
        subjects = ["The heat release rate", "The rate of reaction heat generation", "The heat output of the reaction"],
        alternatives = ["The thermal power of the reaction", "The heat liberated per second by polymerization"]),
    (name = "wall fouling",
        subjects = ["The fouling resistance", "The extent of wall fouling", "The amount of scale on the wall"],
        alternatives = ["The buildup on the heat transfer surface", "The thickness of the deposit inside the vessel"])
]

# Four reports at each level use familiar terms in another word order -
const FAMILIAR = [
    ["We recorded a very low value for", "We saw an unusually low reading for",
        "The operator reported a large shortfall in", "The log shows an extremely low value for"],
    ["We recorded a slightly low value for", "We saw a somewhat low reading for",
        "The operator reported a small shortfall in", "The log shows a slightly low value for"],
    ["We recorded a slightly high value for", "We saw a somewhat high reading for",
        "The operator reported a small excess in", "The log shows a slightly high value for"],
    ["We recorded a very high value for", "We saw an unusually high reading for",
        "The operator reported a large excess in", "The log shows an extremely high value for"]
]

# The held-out sentences change both the subject and the description of the level -
const NEW = [
    ["is way beneath the target", "has fallen to a fraction of the expected value", "is far beneath the bottom of the usual range"],
    ["is a shade under the target", "falls just short of the expected value", "is a touch below par"],
    ["is a shade over the target", "just exceeds the expected value", "is a touch above par"],
    ["is through the roof", "has soared well past the expected value", "is off the top of the chart"]
]

"""
    make_entries() -> DataFrame

Return 600 distinct synthetic operator and laboratory notes with topic, level
(1 to 4) and wording. The training corpus uses only familiar wording.
"""
function make_entries()::DataFrame

    # Label every combination of topic and level -
    entries = DataFrame(entry = String[], topic = String[], level = Int[], wording = String[])
    for topic ∈ TOPICS

        # Use exactly 19 familiar and six held-out descriptions per level -
        for k ∈ 1:4

            # Combine three familiar subjects with five descriptions of the level -
            for subject ∈ topic.subjects, phrase ∈ LEVEL_PHRASES[k]

                # Keep the topic and level separate from the text the reader receives -
                push!(entries, ("$subject $phrase.", topic.name, k, "familiar"))
            end

            # Add four reports with the level before the subject -
            for prefix ∈ FAMILIAR[k]

                # Lowercase the article in the middle of a sentence -
                subject = lowercasefirst(first(topic.subjects))
                push!(entries, ("$prefix $subject.", topic.name, k, "familiar"))
            end

            # Hold out the alternative descriptions of the same process quantity -
            for subject ∈ topic.alternatives, phrase ∈ NEW[k]

                # Each new sentence describes one of the same four levels -
                push!(entries, ("$subject $phrase.", topic.name, k, "new"))
            end
        end
    end
    return entries
end

"""
    make_notes(rng::AbstractRNG, entries::DataFrame, number_of_notes::Int) -> Vector{String}

Write shift notes with one familiar entry per topic, in a random order.

### Arguments
- `rng::AbstractRNG`: the random number generator.
- `entries::DataFrame`: the entries from `make_entries()`.
- `number_of_notes::Int`: the number of notes.

### Returns
- `Vector{String}`: the notes.
"""
function make_notes(rng::AbstractRNG, entries::DataFrame, number_of_notes::Int)::Vector{String}

    # Collect familiar sentences by topic -
    familiar = entries[entries.wording .== "familiar", :];
    lists = [familiar[familiar.topic .== topic.name, :entry] for topic ∈ TOPICS];
    notes = String[];

    # Assemble one note per simulated shift -
    for _ ∈ 1:number_of_notes

        # Shuffle the topics before drawing one entry per topic -
        sentences = String[];
        for t ∈ random_order(rng, length(TOPICS))

            # Sample a familiar sentence at a random level -
            push!(sentences, rand(rng, lists[t]));
        end

        # Separate the six sentences with spaces -
        push!(notes, join(sentences, " "));
    end
    return notes
end


# Check the log before writing the table and training notes -
entries = make_entries();
if !allunique(entries.entry)

    # Reject duplicate wording across the split -
    error("an entry appears twice")
end

# Write both files in the same order on every build -
CSV.write(TARGET, entries);
write(joinpath(ARGS[1], "notes.txt"), join(make_notes(Xoshiro(5820), entries, NUMBER_OF_NOTES), "\n"));
println("wrote $(nrow(entries)) entries, $(count(==("new"), entries.wording)) with new wording")

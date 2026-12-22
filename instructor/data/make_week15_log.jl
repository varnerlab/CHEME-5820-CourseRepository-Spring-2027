# Instructor-only script: writes the shift log entries of the L15c example. Students never run it.
#
# Each entry is one sentence about one topic of a fed-batch bioreactor, at one of four levels, from
# very low (1) to very high (4). The heads of the example train on the entries with familiar wording.
# The entries with new wording use expressions that no familiar entry has, and only test the heads.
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

# The six topics of the shift log: the subjects of the combined sentences, the other
# sentences with familiar wording, and the sentences with new wording. Each list goes from level 1 to level 4 -
const TOPICS = [
    (name = "cells",
        subjects = ["The cell density", "The cell count", "The cell concentration"],
        familiar = [
            ["There are very few cells in the reactor.", "Growth has been terrible.", "The cells have barely multiplied.", "We are far short on cells."],
            ["There are fewer cells than planned.", "Growth has been a bit disappointing.", "The cells are multiplying slowly.", "We are a little short on cells."],
            ["There are more cells than planned.", "Growth has been good.", "The cells are multiplying nicely.", "We have a few more cells than expected."],
            ["The reactor is packed with cells.", "Growth has been spectacular.", "The cells are multiplying like crazy.", "We have far more cells than expected."]],
        new = [
            ["The culture is thin and struggling.", "Hardly any biomass so far.", "We can barely find a cell under the microscope.", "This batch refuses to grow.", "The population is tiny.", "The inoculum never took off."],
            ["The culture is running a little behind schedule.", "Biomass is lagging a little.", "The population is slightly smaller than it should be.", "Expansion is a bit sluggish.", "We hoped for a somewhat bigger population by now.", "The batch is growing, just not as quickly as planned."],
            ["The culture is slightly ahead of schedule.", "Biomass is a touch better than we hoped.", "The population is slightly bigger than it should be.", "Expansion is going rather well.", "The batch is growing a bit faster than planned.", "We have a pleasantly large population."],
            ["The culture is booming.", "Biomass is through the roof.", "The population has exploded.", "I have never seen a batch this dense.", "Expansion is off the charts.", "The broth is thick with life."]]),
    (name = "glucose",
        subjects = ["The glucose level", "The glucose concentration", "Glucose"],
        familiar = [
            ["There is hardly any glucose left.", "The cells have burned through the glucose.", "Glucose has fallen close to zero.", "The medium has run out of glucose."],
            ["Some of the glucose is gone.", "The cells have used a good part of the glucose.", "Glucose has come down a bit.", "The medium could use more glucose."],
            ["There is enough glucose for now.", "The cells still have a fair amount of glucose.", "Glucose is holding up well.", "The medium has a decent amount of glucose."],
            ["There is a huge amount of glucose.", "The cells have hardly touched the glucose.", "Glucose is sky high.", "The medium is very rich in glucose."]],
        new = [
            ["The sugar is almost gone.", "We are nearly out of sugar.", "Sugar has all but vanished.", "The broth has next to no sugar in it.", "Carbon source: practically exhausted.", "The cells have licked the plate clean of sugar."],
            ["The sugar has dropped somewhat.", "Sugar is on the lean side.", "Sugar is a tad short.", "The broth is slightly poor in sugar.", "The sugar stock has shrunk a little.", "We have a bit less sugar than we should."],
            ["There is a comfortable amount of sugar.", "Sugar is slightly on the rich side.", "We have a bit more sugar than we should.", "The broth is slightly rich in sugar.", "The sugar stock is comfortable.", "Sugar sits a notch above the usual mark."],
            ["The broth is loaded with sugar.", "The cells are swimming in sugar.", "Sugar is overflowing.", "The broth is as sweet as syrup.", "There is way too much sugar.", "The sugar reading is through the ceiling."]]),
    (name = "glutamine",
        subjects = ["The glutamine level", "The glutamine concentration", "Glutamine"],
        familiar = [
            ["There is hardly any glutamine left.", "The cells have burned through the glutamine.", "Glutamine has fallen close to zero.", "The medium has run out of glutamine."],
            ["Some of the glutamine is gone.", "The cells have used a good part of the glutamine.", "Glutamine has come down a bit.", "The medium could use more glutamine."],
            ["There is enough glutamine for now.", "The cells still have a fair amount of glutamine.", "Glutamine is holding up well.", "The medium has a decent amount of glutamine."],
            ["There is a huge amount of glutamine.", "The cells have hardly touched the glutamine.", "Glutamine is sky high.", "The medium is very rich in glutamine."]],
        new = [
            ["The cells have eaten nearly all of the glutamine.", "We are nearly out of glutamine.", "Glutamine has all but vanished.", "The broth has next to no glutamine in it.", "Gln: practically exhausted.", "The glutamine stock is wiped out."],
            ["Glutamine is getting scarce.", "The glutamine reserve is shrinking.", "Glutamine is a tad short.", "The broth is slightly poor in glutamine.", "The glutamine stock has shrunk a little.", "We have a bit less Gln than we should."],
            ["There is a comfortable amount of glutamine.", "The glutamine reserve looks healthy.", "We have a bit more Gln than we should.", "The broth is slightly rich in glutamine.", "The glutamine stock is comfortable.", "Glutamine sits a notch above the usual mark."],
            ["Glutamine is abundant.", "The cells are swimming in glutamine.", "Glutamine is overflowing.", "There is way too much glutamine.", "The Gln reading is through the ceiling.", "The broth is saturated with glutamine."]]),
    (name = "lactate",
        subjects = ["The lactate level", "The lactate concentration", "Lactate"],
        familiar = [
            ["There is hardly any lactate.", "The cells have made almost no lactate.", "Lactate is close to zero.", "The medium is nearly free of lactate."],
            ["There is only a little lactate.", "The cells have made some lactate, but not much.", "Lactate is staying down.", "The medium has a small amount of lactate."],
            ["There is a fair amount of lactate.", "The cells have made quite a bit of lactate.", "Lactate is climbing.", "The medium is getting sour from lactate."],
            ["There is a huge amount of lactate.", "The cells are pouring out lactate.", "Lactate is sky high.", "The medium is full of lactate."]],
        new = [
            ["Almost no lactic acid has built up.", "Lactic acid is barely detectable.", "The broth has next to no lactic acid in it.", "Hardly a trace of lactic acid.", "The cells are not souring the broth at all.", "Acid byproduct: practically none."],
            ["Only a modest amount of lactic acid has formed.", "There is less lactic acid than we expected.", "Lactic acid is a tad under the usual mark.", "The broth is only faintly sour.", "A bit less lactic acid than we should see.", "Acid byproduct is slightly down."],
            ["Lactic acid is creeping up.", "There is more lactic acid than we expected.", "Lactic acid is a notch above the usual mark.", "The broth is turning slightly sour.", "A bit more lactic acid than we should see.", "Acid byproduct is slightly up."],
            ["Lactic acid is piling up fast.", "Lactic acid has shot up.", "The broth is swimming in lactic acid.", "There is way too much lactic acid.", "The broth has gone completely sour.", "The lactic acid reading is through the ceiling."]]),
    (name = "feed rate",
        subjects = ["The feed rate", "The speed of the feed pump", "The pump speed"],
        familiar = [
            ["The feed is almost off.", "Very little feed goes in when the pump runs.", "The pump is crawling.", "We are feeding a tiny amount."],
            ["The feed is on the slow side.", "Not much feed goes in when the pump runs.", "The pump is going slowly.", "We are feeding a small amount."],
            ["The feed is on the fast side.", "A good amount of feed goes in when the pump runs.", "The pump is going quickly.", "We are feeding a large amount."],
            ["The feed is as fast as it goes.", "A flood of feed goes in when the pump runs.", "The pump is racing.", "We are feeding a huge amount."]],
        new = [
            ["Feeding is just a trickle.", "The pump barely drips.", "The feed line is nearly shut.", "Feed comes in drop by drop.", "The pump is practically idling.", "We are giving the reactor next to nothing."],
            ["Feeding is gentle.", "The pump is turned down a little.", "The feed line is open only partway.", "Feed comes in a bit slowly.", "The pump is running a notch below its usual speed.", "We are giving the reactor slightly less than usual."],
            ["Feeding is generous.", "The pump is turned up a little.", "The feed line is open more than usual.", "Feed comes in a bit quickly.", "The pump is running a notch above its usual speed.", "We are giving the reactor slightly more than usual."],
            ["Feeding is at full blast.", "The pump is wide open.", "The feed line is fully open.", "Feed is gushing in.", "The pump is running flat out.", "We are pouring feed into the reactor."]]),
    (name = "feed trigger",
        subjects = ["The glucose set point that starts the feed", "The feed trigger", "The trigger of the feed pump"],
        familiar = [
            ["The feed starts only when glucose is almost gone.", "We wait as long as possible before feeding.", "Feeding begins very late.", "The pump stays off until glucose hits bottom."],
            ["The feed starts when glucose is fairly low.", "We wait a while before feeding.", "Feeding begins a bit late.", "The pump stays off until glucose is quite low."],
            ["The feed starts before glucose is really low.", "We do not wait long before feeding.", "Feeding begins a bit early.", "The pump comes on while some glucose is left."],
            ["The feed starts while there is still plenty of glucose.", "We do not wait at all before feeding.", "Feeding begins very early.", "The pump comes on as soon as glucose dips."]],
        new = [
            ["We only feed at the last minute, when the sugar is nearly gone.", "The pump waits until the cells are starving.", "We hold back the feed until the very last moment.", "The pump only switches on in an emergency.", "The feed is triggered far too late.", "The switch-on point is at rock bottom."],
            ["We let the sugar run down a little before we feed.", "The pump is in no hurry to start.", "We hold back the feed for a little while.", "The pump switches on slightly later than usual.", "The feed is triggered a touch late.", "The switch-on point is a notch below the usual mark."],
            ["We feed a little ahead of any shortage.", "The pump starts a little early.", "The pump switches on slightly sooner than usual.", "The feed is triggered a touch early.", "The switch-on point is a notch above the usual mark.", "We give the feed a small head start."],
            ["We feed long before the sugar runs short.", "The pump starts at the first sign of falling sugar.", "The pump switches on way ahead of time.", "The feed is triggered far too early.", "The switch-on point is through the ceiling.", "We give the feed an enormous head start."]]),
]

"""
    make_entries() -> DataFrame

List every entry with its topic, its level, and its wording.

### Returns
- `DataFrame`: the columns `entry::String`, `topic::String`, `level::Int`, and `wording::String`, which is
  `"familiar"` or `"new"`.
"""
function make_entries()::DataFrame
    entries = DataFrame(entry = String[], topic = String[], level = Int[], wording = String[]);
    for topic ∈ TOPICS
        for k ∈ 1:4
            for subject ∈ topic.subjects
                for phrase ∈ LEVEL_PHRASES[k]
                    push!(entries, (subject * " " * phrase * ".", topic.name, k, "familiar"));
                end
            end
            for sentence ∈ topic.familiar[k]
                push!(entries, (sentence, topic.name, k, "familiar"));
            end
            for sentence ∈ topic.new[k]
                push!(entries, (sentence, topic.name, k, "new"));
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
    familiar = entries[entries.wording .== "familiar", :];
    lists = [familiar[familiar.topic .== topic.name, :entry] for topic ∈ TOPICS];
    notes = String[];
    for _ ∈ 1:number_of_notes
        sentences = String[];
        for t ∈ random_order(rng, length(TOPICS))
            push!(sentences, rand(rng, lists[t]));
        end
        push!(notes, join(sentences, " "));
    end
    return notes
end

entries = make_entries();
if !allunique(entries.entry)
    error("an entry appears twice")
end
CSV.write(TARGET, entries);
write(joinpath(ARGS[1], "notes.txt"), join(make_notes(Xoshiro(5820), entries, NUMBER_OF_NOTES), "\n"));
println("wrote $(nrow(entries)) entries, $(count(==("new"), entries.wording)) with new wording")

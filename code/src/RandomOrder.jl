# RandomOrder.jl
#
# Random orders that are the same in every Julia version.

"""
    random_order(number_of_items::Int) -> Vector{Int}
    random_order(rng::AbstractRNG, number_of_items::Int) -> Vector{Int}

Return the numbers `1` to `number_of_items` in a random order. Every order has the same probability.

With the same seed, this function returns the same order in every Julia version that the course
supports. Julia's own `randperm(...)` and `shuffle(...)` functions do not: their orders changed
between Julia 1.12 and Julia 1.13. The course uses `random_order(...)` to split data into training
and test sets, so that the split always matches the saved models and the numbers in the notebooks.

### Arguments
- `rng::AbstractRNG`: the random number generator. Without this argument, the function uses the
    generator that `Random.seed!(...)` sets.
- `number_of_items::Int`: how many numbers to put in order.

### Returns
- `Vector{Int}`: the numbers `1` to `number_of_items`, each exactly once.
"""
function random_order(rng::AbstractRNG, number_of_items::Int)::Vector{Int}

    # check the input, before we build the list -
    if number_of_items < 0
        throw(ArgumentError("the number of items must be zero or larger, got $(number_of_items)"))
    end

    # initialize -
    order = collect(1:number_of_items);
    largest = 3; # the largest candidate position: one less than a power of two, and at least i - 1

    # visit the list from the front, and swap each entry with a random entry at or before its position -
    for i ∈ 2:number_of_items

        # draw a whole number from 0 to largest, and draw again until the number is below i -
        offset = i;
        while offset >= i
            random_bits = floor(Int, rand(rng) * 2.0^52); # 52 random bits, from one call to rand
            offset = random_bits & largest; # keep only the lowest bits
        end

        # swap -
        j = offset + 1;
        saved = order[i];
        order[i] = order[j];
        order[j] = saved;

        # the next position needs one more bit -
        if i == largest + 1
            largest = 2 * largest + 1;
        end
    end

    return order
end

function random_order(number_of_items::Int)::Vector{Int}
    return random_order(Random.default_rng(), number_of_items)
end

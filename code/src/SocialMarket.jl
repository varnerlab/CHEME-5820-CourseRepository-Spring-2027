# ================================================================================================ #
# SocialMarket.jl
#
# A market of traders on a social graph (week 16, L16a). Each social trader has a hidden color from -K to K.
# Its policy gives a Buy, Hold, or Sell signal, and the ladder moves the color one step for the signal. A
# trader at the Buy end K intends to buy, a trader at the Sell end -K intends to sell, and the colors between
# them look like Hold to the other traders. The orders go into a buy queue and a sell queue, and a constant-product dealer
# sets the price.
#
# Signals and intentions use one code: Buy = 1, Hold = 0, Sell = -1.
#
# Functions in this file:
#   (policy::MyTraderPolicyModel)(s, b)   call a policy like a function to get its signal for color s and bin b
#   neighborhoodbin(...)  the bin (-4 to 4) of a trader, from what it sees and how many it follows
#   searchgraph(...)      the follow graph as a course directed graph, for findshortestpath(...)
#   followercounts(...)   the number of followers of each trader
#   traderlinks(...)      the pairs of traders where one follows the other, the links of a picture of the graph
#   traderpositions(...)  the place of each trader in a picture of the graph
#   dealerprice(...)      the dealer's price, cash / shares
#   step!(...)            one step of the market: traders, budgets, queues, matching, the dealer, canceling
#   simulate(...)         a run of many steps, with a record of each step
#   assignpolicy!(...)    give a group of traders another policy
#   learnattention!(...)  learn whom to follow with the weighted majority algorithm
# ================================================================================================ #

"""
    (policy::MyTraderPolicyModel)(s::Int64, b::Int64) -> Int64

Call a `MyTraderPolicyModel` like a function: `policy(s, b)` returns the signal of the policy for own color
`s` and bin `b`, Buy (`1`), Hold (`0`), or Sell (`-1`). The signal is the base-3 digit at position `b + 4`
of the rule number of the base rule that the policy gives the middle color `s`, minus one.

### Arguments
- `policy::MyTraderPolicyModel`: the policy.
- `s::Int64`: the own color, a middle color from `-K + 1` to `K - 1`, with `K = div(policy.colors - 1, 2)`.
  A trader at either end of the ladder returns to color `0` and uses no signal.
- `b::Int64`: the bin, from `-4` to `4`.

### Returns
- `Int64`: the signal: `1` Buy, `0` Hold, or `-1` Sell.

### Example
```julia
policy = build(MyTraderPolicyModel, (colors = 5, rules = Dict(-1 => 6426, 0 => 6426, 1 => 6426)));
signal = policy(0, 3); # 1: Rule 6426 signals Buy in bin 3
```
"""
function (policy::MyTraderPolicyModel)(s::Int64, b::Int64)::Int64

    # check the arguments -
    K = div(policy.colors - 1, 2); # the colors run from -K to K
    if (s < -K + 1) || (s > K - 1) # only a middle color has a base rule
        throw(ArgumentError("s must be a middle color from $(-K + 1) to $(K - 1)"));
    end
    if (b < -4) || (b > 4) # nine bins
        throw(ArgumentError("b must be between -4 and 4"));
    end

    # the signal: the digit of the base rule at position b + 4, minus one -
    digit = digits(policy.rules[s], base = 3, pad = 9); # digit[b + 5] is the digit at position b + 4, because Julia counts from 1

    # return the signal -
    return digit[b + 5] - 1;
end

"""
    neighborhoodbin(total::Int64, followed::Int64) -> Int64

Compute the bin of a trader, a whole number from `-4` to `4`. The trader adds up what it sees from the
traders it follows (Buy = `1`, Hold = `0`, Sell = `-1`), so `total` runs from `-followed` to `followed`.
The bin is `4 ⋅ total / followed`, rounded to the nearest whole number, with halves rounded down, toward
Sell. For a trader who follows 4 traders, the bin is the sum itself.

### Arguments
- `total::Int64`: the sum of what the trader sees.
- `followed::Int64`: the number of traders it follows, at least `1`.

### Returns
The bin, from `-4` to `4`.

### Example
```julia
bin = neighborhoodbin(-1, 4); # -1: one Sell and three Hold
```
"""
function neighborhoodbin(total::Int64, followed::Int64)::Int64

    # check the arguments -
    if followed < 1 # a trader who follows no one has no bin
        throw(ArgumentError("followed must be at least 1"));
    end

    # round 4 ⋅ total / followed with halves down: ceil(4 ⋅ total / followed - 1/2) = cld(8 ⋅ total - followed, 2 ⋅ followed).
    # cld(a, b) is the ceiling of a / b, computed in whole numbers -
    return cld(8 * total - followed, 2 * followed);
end

# -- SOCIAL GRAPHS ------------------------------------------------------------------------------- #
# build(MySocialGraphModel, ...) in Factory.jl calls _followlists(kind, ...). Julia picks the method
# below that matches the type of kind. Each method returns followed, where followed[i] lists the
# traders that trader i follows; the price-sensitive traders follow no one.

# the grid: each trader follows its 4 neighbors on a square grid that wraps around at its edges -
function _followlists(kind::GridSocialGraph, data::NamedTuple, pricesensitive::Vector{Int64}, rng::AbstractRNG)::Vector{Vector{Int64}}

    # initialize -
    N = data.number_of_traders; # the number of traders
    side = isqrt(N); # the side of the square: isqrt is the whole-number square root

    # check the settings -
    if (side * side != N) || (side < 3) # a square with 4 different neighbors for each trader
        throw(ArgumentError("a grid needs a square number of traders, at least 9"));
    end

    # trader k sits in row r and column c, with k = (r - 1) ⋅ side + c -
    followed = Vector{Vector{Int64}}(undef, N); # trader i => the traders it follows
    for r ∈ 1:side
        for c ∈ 1:side
            k = (r - 1) * side + c; # the trader in row r, column c
            if k in pricesensitive # a price-sensitive trader follows no one
                followed[k] = Int64[];
            else
                up = (mod1(r - 1, side) - 1) * side + c; # mod1 wraps 0 around to side
                down = (mod1(r + 1, side) - 1) * side + c; # and side + 1 around to 1
                left = (r - 1) * side + mod1(c - 1, side);
                right = (r - 1) * side + mod1(c + 1, side);
                followed[k] = [up, down, left, right];
            end
        end
    end

    # return the lists -
    return followed;
end

# the random graph: each trader follows a Poisson number of traders, chosen at random -
function _followlists(kind::RandomSocialGraph, data::NamedTuple, pricesensitive::Vector{Int64}, rng::AbstractRNG)::Vector{Vector{Int64}}

    # initialize -
    N = data.number_of_traders; # the number of traders
    followed = Vector{Vector{Int64}}(undef, N); # trader i => the traders it follows

    # each trader in turn -
    for i ∈ 1:N
        if i in pricesensitive # a price-sensitive trader follows no one
            followed[i] = Int64[];
        else
            n = rand(rng, Poisson(data.mean_followed)); # how many traders i follows
            n = clamp(n, 1, N - 1); # at least one, and at most everyone else
            others = shuffle(rng, setdiff(1:N, [i])); # every other trader, in a random order
            followed[i] = sort(others[1:n]); # the first n of them
        end
    end

    # return the lists -
    return followed;
end

# pick one of the candidates, with a chance proportional to 1 + its followers so far -
function _pickpreferential(candidates::Vector{Int64}, followers::Vector{Int64}, rng::AbstractRNG)::Int64

    # the total of the weights 1 + followers -
    total = 0.0;
    for j ∈ candidates
        total = total + 1 + followers[j];
    end

    # walk along the weights until their running sum passes a random point between 0 and total -
    point = total * rand(rng); # a random point between 0 and total
    runningsum = 0.0;
    for j ∈ candidates
        runningsum = runningsum + 1 + followers[j];
        if point < runningsum # the point falls inside the weight of candidate j
            return j;
        end
    end

    # rounding can leave the point at the very end; return the last candidate -
    return last(candidates);
end

# the preferential-attachment graph: traders join in a random order and prefer traders with many followers -
function _followlists(kind::PreferentialSocialGraph, data::NamedTuple, pricesensitive::Vector{Int64}, rng::AbstractRNG)::Vector{Vector{Int64}}

    # initialize -
    N = data.number_of_traders; # the number of traders
    followed = Vector{Vector{Int64}}(undef, N); # trader i => the traders it follows
    followers = zeros(Int64, N); # followers[j] counts the traders who follow j so far
    order = shuffle(rng, collect(1:N)); # the order in which the traders join
    joined = Int64[]; # the traders who have joined so far

    # each trader joins in turn and follows some of the traders who joined before it -
    for i ∈ order
        followed[i] = Int64[];
        if !(i in pricesensitive) # a price-sensitive trader follows no one
            n = rand(rng, Poisson(data.mean_followed)); # how many traders i follows
            n = clamp(n, 1, N - 1); # at least one, and at most everyone else
            candidates = copy(joined); # i can follow any trader who joined before it
            if isempty(candidates) # the first trader to join: it may follow anyone
                candidates = setdiff(1:N, [i]);
            end
            n = min(n, length(candidates)); # no more than the traders available
            for pick ∈ 1:n
                j = _pickpreferential(candidates, followers, rng); # a trader, more likely one with many followers
                push!(followed[i], j);
                followers[j] = followers[j] + 1; # j has one more follower
                candidates = setdiff(candidates, [j]); # no repeats
            end
            sort!(followed[i]);
        end
        push!(joined, i); # i can now be followed
    end

    # return the lists -
    return followed;
end

# the small-world graph: a ring of nearest traders, with some links moved to random traders -
function _followlists(kind::SmallWorldSocialGraph, data::NamedTuple, pricesensitive::Vector{Int64}, rng::AbstractRNG)::Vector{Vector{Int64}}

    # initialize -
    N = data.number_of_traders; # the number of traders
    m = data.mean_followed; # each trader follows its m nearest traders on the ring
    if (m < 1) || (m > N - 1) # at least one, and at most everyone else
        throw(ArgumentError("mean_followed must be between 1 and number_of_traders - 1"));
    end
    left = cld(m, 2); # the nearest traders on the left; cld rounds up, so the extra one is on the left when m is odd
    right = m - left; # the nearest traders on the right
    followed = Vector{Vector{Int64}}(undef, N); # trader i => the traders it follows

    # each trader in turn -
    for i ∈ 1:N
        followed[i] = Int64[];
        if !(i in pricesensitive) # a price-sensitive trader follows no one

            # the nearest traders on the ring; mod1 wraps the positions around the ring -
            for k ∈ 1:left
                push!(followed[i], mod1(i - k, N));
            end
            for k ∈ 1:right
                push!(followed[i], mod1(i + k, N));
            end

            # move each link to a random trader with the chance rewire, keeping no self-links and no repeats -
            for k ∈ eachindex(followed[i])
                if rand(rng) < data.rewire
                    choices = setdiff(1:N, vcat([i], followed[i])); # traders i does not follow yet
                    if !isempty(choices)
                        followed[i][k] = rand(rng, choices); # the link now points to a random trader
                    end
                end
            end
            sort!(followed[i]);
        end
    end

    # return the lists -
    return followed;
end

"""
    searchgraph(graph::MySocialGraphModel) -> MySimpleDirectedGraphModel

Write the social graph as a course directed graph, so that the week 4 search code can run on it. For
each trader `i` who follows trader `j`, the graph has an edge from `j` to `i` with weight `1`: a Sell
order spreads from `j` to `i`. Each trader also gets an edge to itself with weight `0`, so that node
`k` of the graph is trader `k`, even for a trader who follows no one and has no followers.

With unit weights, the distance from a trader `j` that `findshortestpath(...)` returns is the search
level: the fewest links a Sell order needs to reach each trader from `j`.

### Arguments
- `graph::MySocialGraphModel`: the social graph.

### Returns
A `MySimpleDirectedGraphModel` with one node per trader.

### Example
```julia
search = searchgraph(graph);
(levels, _) = findshortestpath(search, search.nodes[1]; algorithm = DijkstraAlgorithm());
```
"""
function searchgraph(graph::MySocialGraphModel)::MySimpleDirectedGraphModel

    # initialize -
    N = length(graph.followed); # the number of traders
    edges = Dict{Int64, MyGraphEdgeModel}(); # edge number => edge
    counter = 1; # the number of the next edge

    # an edge with weight 0 from each trader to itself, so that every trader is a node -
    for k ∈ 1:N
        edges[counter] = build(MyGraphEdgeModel, (id = counter, source = k, target = k, weight = 0.0));
        counter = counter + 1;
    end

    # an edge with weight 1 from j to i for each trader i who follows j -
    for i ∈ 1:N
        for j ∈ graph.followed[i]
            edges[counter] = build(MyGraphEdgeModel, (id = counter, source = j, target = i, weight = 1.0));
            counter = counter + 1;
        end
    end

    # build the course directed graph from the edges (Factory.jl) -
    return build(MySimpleDirectedGraphModel, edges);
end

"""
    followercounts(graph::MySocialGraphModel) -> Vector{Int64}

Count the followers of each trader.

### Arguments
- `graph::MySocialGraphModel`: the social graph.

### Returns
A `Vector{Int64}`: entry `j` is the number of traders who follow trader `j`.

### Example
```julia
counts = followercounts(graph);
hub = argmax(counts); # the trader with the most followers
```
"""
function followercounts(graph::MySocialGraphModel)::Vector{Int64}

    # initialize -
    counts = zeros(Int64, length(graph.followed)); # counts[j] is the number of followers of j

    # each link from i to a trader j that i follows adds one follower to j -
    for i ∈ eachindex(graph.followed)
        for j ∈ graph.followed[i]
            counts[j] = counts[j] + 1;
        end
    end

    # return the counts -
    return counts;
end

# -- PICTURES OF A SOCIAL GRAPH ------------------------------------------------------------------ #
# traderpositions(...) gives the place of each trader in a picture of the graph, and traderlinks(...)
# gives the links to draw. Julia picks the _positions(...) method below that matches the kind of graph,
# as it does for _followlists(...): each kind of graph keeps its own shape.

"""
    traderlinks(graph::MySocialGraphModel) -> Vector{Tuple{Int64, Int64}}

List the links to draw in a picture of the social graph. A link joins two traders when one of them
follows the other. Each pair of traders appears once, with the smaller trader number first.

On a `GridSocialGraph`, the links that wrap around from one edge of the grid to the opposite edge are
left out, because in a picture they would cross the whole grid.

### Arguments
- `graph::MySocialGraphModel`: the social graph.

### Returns
A `Vector{Tuple{Int64, Int64}}`: each entry `(i, j)`, with `i < j`, is a pair of traders where `i`
follows `j`, `j` follows `i`, or both.

### Example
```julia
links = traderlinks(graph);
(i, j) = first(links); # one of these two traders follows the other
```
"""
function traderlinks(graph::MySocialGraphModel)::Vector{Tuple{Int64, Int64}}

    # initialize -
    N = length(graph.followed); # the number of traders
    side = isqrt(N); # the side of the square, used only by the grid
    is_grid = (graph.kind isa GridSocialGraph); # does the graph wrap around the edges of a grid?
    links = Tuple{Int64, Int64}[]; # the pairs of traders to draw
    seen = Set{Tuple{Int64, Int64}}(); # the pairs we have already kept

    # main loop: each trader i and each trader j that i follows -
    for i ∈ 1:N
        for j ∈ graph.followed[i]
            pair = (min(i, j), max(i, j)); # the smaller trader number first

            # on the grid, trader k sits in row div(k - 1, side) + 1 and column mod1(k, side) -
            keep = true;
            if is_grid == true
                row_gap = abs(div(i - 1, side) - div(j - 1, side)); # how many rows apart
                column_gap = abs(mod1(i, side) - mod1(j, side)); # how many columns apart
                if (row_gap > 1) || (column_gap > 1) # the link wraps around an edge
                    keep = false;
                end
            end

            # keep each pair once -
            if (keep == true) && (in(pair, seen) == false)
                push!(links, pair);
                push!(seen, pair);
            end
        end
    end

    # return the links -
    return links;
end

"""
    traderpositions(graph::MySocialGraphModel; seed::Int64 = 5800) -> Array{Float64, 2}

Find the place of each trader in a picture of the social graph. Each kind of graph keeps its own shape:

- `GridSocialGraph()`: the traders sit on the grid, row by row from the top left, as the grid numbers them.
- `SmallWorldSocialGraph()`: the traders sit on a ring in trader-number order, with trader 1 at the top.
- `RandomSocialGraph()` and `PreferentialSocialGraph()`: a spring layout of the traders with links.
  Each link pulls its two traders together, and every pair of these traders pushes apart. A trader
  with many links ends up near the middle. The traders then spread evenly over a circle, so the dots
  do not pile up in the middle: each trader keeps its direction from the middle, and the traders keep
  their order of distance from the middle. A trader with no links, one who follows no one and has no
  followers, sits on a ring around the picture.

The same graph and the same seed give the same picture.

### Arguments
- `graph::MySocialGraphModel`: the social graph.
- `seed::Int64 = 5800`: the seed of the random start of the spring layout.

### Returns
An `Array{Float64, 2}` with one row per trader: column 1 is the `x` and column 2 is the `y` of the
trader, each from `-1` to `1`.

### Throws
- an `ArgumentError` for a `GridSocialGraph()` whose number of traders is not a square with a side of
  2 or more. The `build(...)` function never makes such a grid, but a grid built by hand can be one.

### Example
```julia
positions = traderpositions(graph; seed = 5800);
(x, y) = (positions[1, 1], positions[1, 2]); # the place of trader 1
```
"""
function traderpositions(graph::MySocialGraphModel; seed::Int64 = 5800)::Array{Float64, 2}

    # initialize -
    rng = Xoshiro(seed); # the random numbers of the spring layout

    # Julia picks the method that matches the kind of graph -
    return _positions(graph.kind, graph, rng);
end

# the grid: trader k sits in row r and column c, with k = (r - 1) ⋅ side + c, and the first row on top -
function _positions(kind::GridSocialGraph, graph::MySocialGraphModel, rng::AbstractRNG)::Array{Float64, 2}

    # initialize -
    N = length(graph.followed); # the number of traders
    side = isqrt(N); # the side of the square
    positions = zeros(Float64, N, 2); # row k: the x and y of trader k

    # check the grid: the traders must fill a square with a side of 2 or more, or the lattice has no spacing -
    if (side < 2) || (side * side != N)
        throw(ArgumentError("a grid picture needs a square number of traders with a side of 2 or more, not $(N) traders"));
    end

    # each trader in turn: columns run left to right, rows run top to bottom -
    for k ∈ 1:N
        r = div(k - 1, side) + 1; # the row of trader k
        c = mod1(k, side); # the column of trader k
        positions[k, 1] = -1.0 + 2.0 * (c - 1) / (side - 1); # column 1 at x = -1, column side at x = 1
        positions[k, 2] = 1.0 - 2.0 * (r - 1) / (side - 1); # row 1 at y = 1, row side at y = -1
    end

    # return the positions -
    return positions;
end

# the small world: the traders sit on a ring in trader-number order, trader 1 at the top, then clockwise -
function _positions(kind::SmallWorldSocialGraph, graph::MySocialGraphModel, rng::AbstractRNG)::Array{Float64, 2}

    # initialize -
    N = length(graph.followed); # the number of traders
    positions = zeros(Float64, N, 2); # row i: the x and y of trader i

    # each trader in turn, one step of 2π/N around the ring -
    for i ∈ 1:N
        θ = π / 2 - 2 * π * (i - 1) / N; # the angle of trader i
        positions[i, 1] = cos(θ);
        positions[i, 2] = sin(θ);
    end

    # return the positions -
    return positions;
end

# the random graph: a spring layout -
function _positions(kind::RandomSocialGraph, graph::MySocialGraphModel, rng::AbstractRNG)::Array{Float64, 2}
    return _springlayout(graph, rng);
end

# the preferential-attachment graph: a spring layout, which pulls the hubs to the middle -
function _positions(kind::PreferentialSocialGraph, graph::MySocialGraphModel, rng::AbstractRNG)::Array{Float64, 2}
    return _springlayout(graph, rng);
end

# a spring layout (Fruchterman and Reingold, 1991) of the traders with links: every pair of them pushes apart,
# and each link pulls its two traders together. Then the linked traders spread evenly over a circle, and a trader
# with no links sits on a ring around the picture -
function _springlayout(graph::MySocialGraphModel, rng::AbstractRNG)::Array{Float64, 2}

    # initialize -
    N = length(graph.followed); # the number of traders
    links = traderlinks(graph); # the pairs of traders that pull together
    number_of_iterations = 300; # the number of moves
    inner_radius = 0.85; # the linked traders fill a circle of this radius, inside the ring of radius 1
    start_temperature = 0.1; # the largest move in the first iteration; it falls to 0 by the last
    gravity = 0.1; # the strength of the pull to the middle, which keeps small groups of linked traders close
    smallest = 1e-3; # the smallest distance, so two traders at the same place do not divide by zero
    positions = zeros(Float64, N, 2); # row i: the x and y of trader i
    for i ∈ 1:N
        positions[i, 1] = 2.0 * rand(rng) - 1.0; # a random start in the square from -1 to 1
        positions[i, 2] = 2.0 * rand(rng) - 1.0;
    end

    # the traders with at least one link, and the traders with none -
    has_link = fill(false, N); # has_link[i] is true when trader i follows someone or has a follower
    for (i, j) ∈ links
        has_link[i] = true;
        has_link[j] = true;
    end
    linked = [i for i ∈ 1:N if has_link[i] == true]; # the traders the spring layout moves
    lonely = [i for i ∈ 1:N if has_link[i] == false]; # the traders on the ring
    M = length(linked); # the number of linked traders
    k = sqrt(4.0 / max(M, 1)); # the ideal distance between linked traders, for M traders in a square of area 4

    # main loop: move the linked traders -
    for iteration ∈ 1:number_of_iterations
        temperature = start_temperature * (1.0 - (iteration - 1) / number_of_iterations); # the largest move now
        move = zeros(Float64, N, 2); # row i: the move of trader i in this iteration

        # every pair of linked traders pushes apart, with a force k^2 / distance -
        for a ∈ 1:M
            for b ∈ (a + 1):M
                i = linked[a];
                j = linked[b];
                dx = positions[i, 1] - positions[j, 1];
                dy = positions[i, 2] - positions[j, 2];
                distance = max(sqrt(dx^2 + dy^2), smallest);
                push = k^2 / distance; # the size of the force
                move[i, 1] = move[i, 1] + (dx / distance) * push;
                move[i, 2] = move[i, 2] + (dy / distance) * push;
                move[j, 1] = move[j, 1] - (dx / distance) * push;
                move[j, 2] = move[j, 2] - (dy / distance) * push;
            end
        end

        # each link pulls its two traders together, with a force distance^2 / k -
        for (i, j) ∈ links
            dx = positions[i, 1] - positions[j, 1];
            dy = positions[i, 2] - positions[j, 2];
            distance = max(sqrt(dx^2 + dy^2), smallest);
            pull = distance^2 / k; # the size of the force
            move[i, 1] = move[i, 1] - (dx / distance) * pull;
            move[i, 2] = move[i, 2] - (dy / distance) * pull;
            move[j, 1] = move[j, 1] + (dx / distance) * pull;
            move[j, 2] = move[j, 2] + (dy / distance) * pull;
        end

        # a weak pull to the middle, then a move no longer than the temperature -
        for i ∈ linked
            move[i, 1] = move[i, 1] - gravity * positions[i, 1];
            move[i, 2] = move[i, 2] - gravity * positions[i, 2];
            size_of_move = max(sqrt(move[i, 1]^2 + move[i, 2]^2), 1e-9);
            step_size = min(size_of_move, temperature);
            positions[i, 1] = positions[i, 1] + (move[i, 1] / size_of_move) * step_size;
            positions[i, 2] = positions[i, 2] + (move[i, 2] / size_of_move) * step_size;
        end
    end

    # center the linked traders on their average place -
    if M > 0
        x_middle = 0.0; # the average x of the linked traders
        y_middle = 0.0; # the average y of the linked traders
        for i ∈ linked
            x_middle = x_middle + positions[i, 1] / M;
            y_middle = y_middle + positions[i, 2] / M;
        end
        for i ∈ linked
            positions[i, 1] = positions[i, 1] - x_middle;
            positions[i, 2] = positions[i, 2] - y_middle;
        end

        # spread the linked traders evenly over the circle of radius inner_radius, so the dots do not pile up in the middle.
        # Each trader keeps its angle, and the m-th nearest to the middle moves to the radius inner_radius ⋅ √(m / M):
        # a circle of radius inner_radius ⋅ √(m / M) holds the share m / M of the area, and m of the traders -
        distances = [sqrt(positions[i, 1]^2 + positions[i, 2]^2) for i ∈ linked]; # the distance of each linked trader from the middle
        order = sortperm(distances); # the linked traders, from the nearest to the middle to the farthest
        for m ∈ 1:M
            i = linked[order[m]]; # the m-th nearest trader to the middle
            θ = atan(positions[i, 2], positions[i, 1]); # the angle of trader i
            r = inner_radius * sqrt(m / M); # the new distance of trader i from the middle
            positions[i, 1] = r * cos(θ);
            positions[i, 2] = r * sin(θ);
        end
    end

    # the traders with no links sit on the ring of radius 1, in trader-number order, starting at the top -
    for m ∈ eachindex(lonely)
        θ = π / 2 - 2 * π * (m - 1) / length(lonely); # the angle of the m-th trader with no links
        positions[lonely[m], 1] = cos(θ);
        positions[lonely[m], 2] = sin(θ);
    end

    # return the positions -
    return positions;
end

# -- THE MARKET ---------------------------------------------------------------------------------- #

"""
    dealerprice(dealer::MyDealerModel) -> Float64

The dealer's price, `cash / shares`.

### Arguments
- `dealer::MyDealerModel`: the dealer.

### Returns
The price, a `Float64`.
"""
function dealerprice(dealer::MyDealerModel)::Float64
    return dealer.cash / dealer.shares; # P = W / Q
end

"""
    _dropseatorders!(queue::MyQueue{MyOrderModel}, seats::Vector{Int64}) -> Int64

Remove from `queue` every order placed by a trader in `seats`, and keep the other orders in their order.
We take each order once from the front, and put it back at the back unless its trader is in `seats`; after
one pass, the orders we kept are back in their original order. [`step!`](@ref) uses it to cancel the
orders of the players who leave an open market.

### Arguments
- `queue::MyQueue{MyOrderModel}`: the buy queue or the sell queue; the function changes it.
- `seats::Vector{Int64}`: the traders whose orders we remove.

### Returns
- `Int64`: the number of orders removed.
"""
function _dropseatorders!(queue::MyQueue{MyOrderModel}, seats::Vector{Int64})::Int64

    # initialize -
    removed = 0; # the orders we remove
    number_of_orders = length(queue); # the orders in the queue before the pass

    # take each order once from the front -
    for k ∈ 1:number_of_orders
        order = popfirst!(queue); # the order at the front
        if order.trader in seats # an order of a player who left
            removed = removed + 1;
        else # every other order goes back, behind the orders already kept
            push!(queue, order);
        end
    end

    # return -
    return removed;
end

"""
    step!(market::MySocialMarketModel, t::Int64; outsideprice::Union{Nothing, Float64} = nothing,
        panic::Vector{Int64} = Int64[]) -> NamedTuple

Run step `t` of the market, in this order:
0. In an open market (`refresh > 0`), a new player takes each social trader's seat with the chance
   `refresh`. The new player starts with the starting cash and shares, and keeps the seat's color,
   intention, and policy. The orders the old player left in the queues are canceled.
1. Each social trader looks at each trader it follows with the chance of its attention weight, and
   reads that trader's intention from the last step; a trader it does not look at reads as Hold. It
   turns the sum into a bin with [`neighborhoodbin`](@ref) and moves to the next color that its policy
   and the ladder give, the entry of the policy's table.
   With the chance `news`, it moves one more color up or down. A trader in `panic` moves to the Sell
   end. The Buy end `K` is an intention to buy and the Sell end `-K` an intention to sell, with
   `K = div(colors - 1, 2)`.
2. Each price-sensitive trader reads the price, updates its average μ and spread σ, and, with the chance
   `activity`, intends to buy when the price is below `μ - β ⋅ σ` or to sell when it is above `μ + β ⋅ σ`.
3. Each intention becomes an order at the back of its queue, in a random order, if the trader can back
   it: a Buy order needs the cash for one share at the dealer's price, and a Sell order needs a share.
4. Orders that have waited `patience` steps are canceled.
5. Buy and Sell orders at the fronts of the queues trade one share at the dealer's price, one pair at a
   time. A trader does not trade with itself: when its own orders meet, its older order is canceled.
6. The dealer fills up to `limit` orders from the queue that still holds orders, one share at a time,
   and never sells its last share. Each share trades at the price that keeps `W ⋅ Q` fixed, so after a
   net sale of `x` shares the price is `P_t = P_{t-1} ⋅ (Q / (Q - x))²`.
7. This step's intentions become `lastorders`, which the traders read in the next step.

In steps 5 and 6, an order whose trader can no longer pay, or no longer has a share, is dropped and
counted as rejected. All traders read the intentions of the last step, so they all move together.

### Arguments
- `market::MySocialMarketModel`: the market; the step changes it.
- `t::Int64`: the number of this step.
- `outsideprice::Union{Nothing, Float64}`: the price the price-sensitive traders read (keyword argument).
  The default `nothing` means the dealer's price.
- `panic::Vector{Int64}`: the traders who intend to sell in this step, whatever the policy says (keyword argument).

### Returns
A NamedTuple with the fields `price` (the dealer's price after the step), `buys` and `sells` (the new
orders), `matched` (the pairs that traded with each other), `dealer` (`x`, the net shares the dealer
sold; negative when it bought), `canceled` (the orders canceled), `rejected` (the intentions and orders
the traders could not back), and `buyqueue` and `sellqueue` (the orders still waiting).

### Example
```julia
result = step!(market, 1; panic = [3, 7]);
```
"""
function step!(market::MySocialMarketModel, t::Int64; outsideprice::Union{Nothing, Float64} = nothing,
    panic::Vector{Int64} = Int64[])::NamedTuple

    # initialize -
    graph = market.graph; # whom each trader follows
    dealer = market.dealer; # the dealer
    rng = market.rng; # the market's random number generator
    N = length(graph.followed); # the number of traders
    orders = fill(0, N); # this step's intention of each trader: 1 Buy, 0 Hold (no order), -1 Sell
    market.steps = t; # the market has now run t steps

    # 0. in an open market, a new player takes a social trader's seat with the chance refresh. The new player
    # brings the starting cash and shares, and keeps the seat's color, intention, and policy -
    newplayers = Int64[]; # the seats that get a new player in this step
    if market.refresh > 0.0
        for i ∈ 1:N
            if !(i in graph.pricesensitive) && (rand(rng) < market.refresh)
                market.cash[i] = market.startcash;
                market.holdings[i] = market.startholdings;
                push!(newplayers, i);
            end
        end
    end

    # the orders that the old players left in the queues are canceled, so that a new player never pays for them -
    replaced = 0; # the orders of the old players that we cancel
    if !isempty(newplayers)
        replaced = replaced + _dropseatorders!(market.buyqueue, newplayers);
        replaced = replaced + _dropseatorders!(market.sellqueue, newplayers);
    end

    # 1. the social traders move by their policies and the ladder -
    for i ∈ 1:N
        if !(i in graph.pricesensitive) # only social traders follow a policy

            # add up what trader i sees; a trader it does not look at reads as Hold (0) and adds nothing -
            total = 0;
            for k ∈ eachindex(graph.followed[i])
                j = graph.followed[i][k]; # the k-th trader that i follows
                if rand(rng) < graph.attention[i][k] # i looks at j with the chance of its attention weight
                    total = total + market.lastorders[j]; # j's order from the last step
                end
            end

            # the next color from the table of trader i's policy and the ladder: row own color + K + 1, column bin + 5 -
            K = div(market.policies[i].colors - 1, 2); # the colors run from -K to K
            bin = neighborhoodbin(total, length(graph.followed[i]));
            color = market.policies[i].table[market.colors[i] + K + 1, bin + 5];

            # news: with the chance news, one more color up or down, kept between -K and K -
            if rand(rng) < market.news
                if rand(rng) < 0.5
                    color = color + 1;
                else
                    color = color - 1;
                end
                color = clamp(color, -K, K);
            end

            # a panicked trader sells -
            if i in panic
                color = -K;
            end

            # store the color, and the order it places -
            market.colors[i] = color;
            if color == K # the Buy end
                orders[i] = 1;
            elseif color == -K # the Sell end
                orders[i] = -1;
            end
        end
    end

    # 2. the price-sensitive traders read the price -
    price = dealerprice(dealer); # the dealer's price
    if outsideprice !== nothing # an outside price, such as a real stock price, replaces it
        price = outsideprice;
    end
    for k ∈ eachindex(graph.pricesensitive)
        i = graph.pricesensitive[k]; # the k-th price-sensitive trader

        # update the average μ and the spread σ, each a moving average over about window[k] steps -
        market.average[k] = market.average[k] + (price - market.average[k]) / market.window[k];
        market.spread[k] = market.spread[k] + (abs(price - market.average[k]) - market.spread[k]) / market.window[k];

        # with the chance activity, act when the price leaves the band μ ± β ⋅ σ -
        if rand(rng) < market.activity
            if price < market.average[k] - market.band[k] * market.spread[k] # cheap: buy
                orders[i] = 1;
            elseif price > market.average[k] + market.band[k] * market.spread[k] # dear: sell
                orders[i] = -1;
            end
        end
        if i in panic # a panicked price-sensitive trader sells too
            orders[i] = -1;
        end
    end

    # 3. the new orders join the backs of their queues, in a random order. A trader places a Buy order only
    # with the cash for one share at the dealer's price, and a Sell order only with a share to sell. Its
    # neighbors still read its intention, whether or not it placed the order -
    traders = Int64[]; # the traders who intend to buy or sell this step
    for i ∈ 1:N
        if orders[i] != 0 # not a Hold
            push!(traders, i);
        end
    end
    traders = shuffle(rng, traders); # a random order within the step
    buys = 0; # new Buy orders
    sells = 0; # new Sell orders
    rejected = 0; # orders the traders could not pay for or had no share to fill
    for i ∈ traders
        if orders[i] == 1 # i intends to buy
            if market.cash[i] >= dealerprice(dealer) # enough cash for one share at the dealer's price
                push!(market.buyqueue, MyOrderModel(i, 1, t));
                buys = buys + 1;
            else
                rejected = rejected + 1;
            end
        else # i intends to sell
            if market.holdings[i] >= 1 # at least one share to sell
                push!(market.sellqueue, MyOrderModel(i, -1, t));
                sells = sells + 1;
            else
                rejected = rejected + 1;
            end
        end
    end

    # 4. cancel the orders that have waited patience steps; the oldest orders are at the fronts -
    canceled = replaced; # the orders of the old players count as canceled too
    while !isempty(market.buyqueue) && (t - peek(market.buyqueue).step >= market.patience)
        popfirst!(market.buyqueue);
        canceled = canceled + 1;
    end
    while !isempty(market.sellqueue) && (t - peek(market.sellqueue).step >= market.patience)
        popfirst!(market.sellqueue);
        canceled = canceled + 1;
    end

    # 5. a Buy and a Sell at the fronts trade one share at the dealer's price. An order whose trader can no
    # longer pay, or no longer has a share, is dropped -
    matched = 0;
    while !isempty(market.buyqueue) && !isempty(market.sellqueue)
        buyer = peek(market.buyqueue).trader; # the trader at the front of the buy queue
        seller = peek(market.sellqueue).trader; # the trader at the front of the sell queue
        tradeprice = dealerprice(dealer); # the price of the trade, W / Q
        if buyer == seller # a trader does not trade with itself: its older order is canceled
            if peek(market.buyqueue).step <= peek(market.sellqueue).step # the Buy order is the older one
                popfirst!(market.buyqueue);
            else # the Sell order is the older one
                popfirst!(market.sellqueue);
            end
            canceled = canceled + 1;
        elseif market.cash[buyer] < tradeprice # the buyer cannot pay
            popfirst!(market.buyqueue);
            rejected = rejected + 1;
        elseif market.holdings[seller] < 1 # the seller has no share
            popfirst!(market.sellqueue);
            rejected = rejected + 1;
        else # the buyer pays the seller for one share
            popfirst!(market.buyqueue);
            popfirst!(market.sellqueue);
            market.cash[buyer] = market.cash[buyer] - tradeprice;
            market.holdings[buyer] = market.holdings[buyer] + 1;
            market.cash[seller] = market.cash[seller] + tradeprice;
            market.holdings[seller] = market.holdings[seller] - 1;
            matched = matched + 1;
        end
    end

    # 6. the dealer fills up to limit orders from the queue that still holds orders, one share at a time.
    # Each share trades at the price that keeps W ⋅ Q fixed: W / (Q - 1) when the dealer sells and
    # W / (Q + 1) when it buys. The dealer never sells its last share -
    x = 0; # the net shares the dealer sells: one for each Buy it fills, minus one for each Sell
    filled = 0; # the orders the dealer has filled in this step
    while filled < dealer.limit
        if !isempty(market.buyqueue)
            if dealer.shares - 1.0 < 1.0 # selling one more share would leave the dealer fewer than one
                break;
            end
            order = popfirst!(market.buyqueue); # the Buy order at the front
            fillprice = dealer.cash / (dealer.shares - 1.0); # the price of one share, W / (Q - 1)
            if market.cash[order.trader] < fillprice # the buyer cannot pay: drop the order
                rejected = rejected + 1;
            else # the buyer pays the dealer for one share
                market.cash[order.trader] = market.cash[order.trader] - fillprice;
                market.holdings[order.trader] = market.holdings[order.trader] + 1;
                dealer.cash = dealer.cash + fillprice;
                dealer.shares = dealer.shares - 1.0;
                x = x + 1;
                filled = filled + 1;
            end
        elseif !isempty(market.sellqueue)
            order = popfirst!(market.sellqueue); # the Sell order at the front
            if market.holdings[order.trader] < 1 # the seller has no share: drop the order
                rejected = rejected + 1;
            else # the dealer pays the seller for one share
                fillprice = dealer.cash / (dealer.shares + 1.0); # the price of one share, W / (Q + 1)
                market.cash[order.trader] = market.cash[order.trader] + fillprice;
                market.holdings[order.trader] = market.holdings[order.trader] - 1;
                dealer.cash = dealer.cash - fillprice;
                dealer.shares = dealer.shares + 1.0;
                x = x - 1;
                filled = filled + 1;
            end
        else # both queues are empty
            break;
        end
    end

    # 7. this step's intentions are what the traders read in the next step -
    market.lastorders = orders;

    # return what happened in this step -
    return (price = dealerprice(dealer), buys = buys, sells = sells, matched = matched, dealer = x,
        canceled = canceled, rejected = rejected, buyqueue = length(market.buyqueue),
        sellqueue = length(market.sellqueue));
end

"""
    simulate(market::MySocialMarketModel, number_of_steps::Int64; panicgroup::Vector{Int64} = Int64[],
        panicsteps::UnitRange{Int64} = 1:0, outsideprices::Union{Nothing, Vector{Float64}} = nothing) -> NamedTuple

Run the market for `number_of_steps` more steps with [`step!`](@ref), and record each step. The run
continues from the last step of the market, so we can run a market, change it (for example, give some
traders another policy with [`assignpolicy!`](@ref)), and run it again. Step numbers count from the first
run. During the steps in `panicsteps`, the traders in `panicgroup` intend to sell. With `outsideprices`, the
price-sensitive traders read `outsideprices[k]` at the `k`-th step of this run instead of the dealer's price.

### Arguments
- `market::MySocialMarketModel`: the market; the run changes it.
- `number_of_steps::Int64`: the number of steps.
- `panicgroup::Vector{Int64}`: the traders who panic (keyword argument; default none).
- `panicsteps::UnitRange{Int64}`: the steps of the panic, e.g., `50:60` (keyword argument; default none).
- `outsideprices::Union{Nothing, Vector{Float64}}`: one outside price per step (keyword argument; default
  `nothing`, the dealer's price).

### Returns
A NamedTuple with the fields
- `record::DataFrame`: one row per step, with the columns `step`, `price`, `buys`, `sells`, `matched`,
  `dealer`, `canceled`, `rejected`, `buyqueue`, and `sellqueue` that [`step!`](@ref) returns.
- `firstsell::Vector{Int64}`: entry `i` is the first step of this run at which trader `i` intended to sell,
  or `0` if it never did. With a panic, the count starts at the first panic step, so a Sell before the
  panic does not count.
- `intentions::Matrix{Int64}`: row `k` holds every trader's intention at the `k`-th step of this run
  (`1` Buy, `0` Hold, `-1` Sell), one column per trader.
- `colors::Matrix{Int64}`: row `k` holds every trader's hidden color after the `k`-th step of this run, one
  column per trader. A price-sensitive trader does not follow a policy and keeps color `0`.
- `cash::Matrix{Float64}`: row `k` holds every trader's cash after the `k`-th step of this run.
- `holdings::Matrix{Int64}`: row `k` holds the shares every trader owns after the `k`-th step of this run.

### Example
```julia
result = simulate(market, 1000; panicgroup = [3, 7, 12], panicsteps = 400:450);
```
"""
function simulate(market::MySocialMarketModel, number_of_steps::Int64; panicgroup::Vector{Int64} = Int64[],
    panicsteps::UnitRange{Int64} = 1:0, outsideprices::Union{Nothing, Vector{Float64}} = nothing)::NamedTuple

    # check the arguments -
    if (outsideprices !== nothing) && (length(outsideprices) < number_of_steps) # one price per step
        throw(ArgumentError("outsideprices needs at least number_of_steps prices"));
    end

    # initialize -
    N = length(market.graph.followed); # the number of traders
    record = DataFrame(step = Int64[], price = Float64[], buys = Int64[], sells = Int64[], matched = Int64[],
        dealer = Int64[], canceled = Int64[], rejected = Int64[], buyqueue = Int64[], sellqueue = Int64[]); # one row per step
    firstsell = zeros(Int64, N); # the first step each trader sold; 0 means not yet
    intentions = zeros(Int64, number_of_steps, N); # row k: every trader's intention at the k-th step of this run
    colors = zeros(Int64, number_of_steps, N); # row k: every trader's hidden color after the k-th step
    cash = zeros(Float64, number_of_steps, N); # row k: every trader's cash after the k-th step
    holdings = zeros(Int64, number_of_steps, N); # row k: the shares every trader owns after the k-th step
    first_step = market.steps + 1; # the run continues from the last step of the market
    start = first_step; # the first step at which a Sell counts
    if !isempty(panicsteps) # with a panic, count from its first step
        start = first(panicsteps);
    end

    # run the steps -
    for k ∈ 1:number_of_steps
        t = first_step + k - 1; # the step number, counted from the market's first run

        # the panic group sells during the panic steps -
        panic = Int64[];
        if t in panicsteps
            panic = panicgroup;
        end

        # the outside price of this step, if there is one -
        price = nothing;
        if outsideprices !== nothing
            price = outsideprices[k];
        end

        # one step, and its row of the record -
        result = step!(market, t; outsideprice = price, panic = panic);
        push!(record, (step = t, price = result.price, buys = result.buys, sells = result.sells,
            matched = result.matched, dealer = result.dealer, canceled = result.canceled,
            rejected = result.rejected, buyqueue = result.buyqueue, sellqueue = result.sellqueue));

        # every trader's intention, color, cash, and shares, and the first Sell of each trader -
        intentions[k, :] = market.lastorders;
        colors[k, :] = market.colors;
        cash[k, :] = market.cash;
        holdings[k, :] = market.holdings;
        for i ∈ 1:N
            if (t >= start) && (market.lastorders[i] == -1) && (firstsell[i] == 0) # i intended to sell this step, for the first time
                firstsell[i] = t;
            end
        end
    end

    # return the record, the first Sell steps, and every trader's intention, color, cash, and shares -
    return (record = record, firstsell = firstsell, intentions = intentions, colors = colors, cash = cash,
        holdings = holdings);
end

"""
    assignpolicy!(market::MySocialMarketModel, traders::Vector{Int64}, policy::MyTraderPolicyModel) -> MySocialMarketModel

Give each trader in `traders` the policy `policy`. We use it to mix policies in one market, for example to
give a fraction of the traders a contrarian policy. The new policy must have the same number of colors as
the policies already in the market.

### Arguments
- `market::MySocialMarketModel`: the market; the function changes it.
- `traders::Vector{Int64}`: the traders who get the policy.
- `policy::MyTraderPolicyModel`: the policy.

### Returns
The same market, with the new policies.

### Example
```julia
contrarians = [3, 8, 15];
assignpolicy!(market, contrarians, build(MyTraderPolicyModel, (colors = 5, rules = Dict(-1 => 377, 0 => 377, 1 => 377))));
```
"""
function assignpolicy!(market::MySocialMarketModel, traders::Vector{Int64}, policy::MyTraderPolicyModel)::MySocialMarketModel

    # check the policy and the traders -
    for i ∈ traders
        if (i < 1) || (i > length(market.policies)) # check every trader before changing any
            throw(ArgumentError("trader $(i) is not in the market"));
        end
    end
    if policy.colors != market.policies[1].colors # every color must mean the same thing for every trader
        throw(ArgumentError("the policy must have $(market.policies[1].colors) colors, like the policies in the market"));
    end

    # give each trader the policy -
    for i ∈ traders
        market.policies[i] = policy;
    end

    # return the market -
    return market;
end

"""
    learnattention!(market::MySocialMarketModel, move::Int64; η::Float64 = 0.1) -> Nothing

Update the attention weights of every trader with the weighted majority algorithm, after the price that the
price-sensitive traders read moved by `move`. Each followed trader is an expert, and an expert was right only
when its last intention equals the sign of the move: a Buy (`1`) before a rise (`move = 1`), or a Sell (`-1`)
before a fall (`move = -1`). Every other expert was wrong, including one that held, and its weight is multiplied by `1 - η`. Then each trader rescales its weights so that they add up to its total
attention at the start, `market.attentiontotal[i]`, and caps each weight at `1.0`, because a weight is the
chance of looking; a capped weight can leave the sum below the total. Nothing changes when `move == 0`, and
a trader whose weights are all zero keeps them.

The weights live in `market.graph`, so a second market built on the same graph sees the new weights too.

### Arguments
- `market::MySocialMarketModel`: the market; the function changes `market.graph.attention`.
- `move::Int64`: the sign of the next change of the price: `-1` a fall, `0` no change, `1` a rise.
- `η::Float64`: the learning rate, between `0` and `1` (keyword argument; default `0.1`).

### Returns
- `nothing`.

### Example
```julia
move = Int64(sign(price[k + 1] - price[k])); # the sign of the next change of the price
learnattention!(market, move; η = 0.1);
```
"""
function learnattention!(market::MySocialMarketModel, move::Int64; η::Float64 = 0.1)::Nothing

    # check the learning rate -
    if !((η > 0.0) && (η < 1.0)) # the weight of a wrong expert must shrink, and stay above zero; NaN fails too
        throw(ArgumentError("the learning rate η must be between 0 and 1"));
    end

    # no move: no expert was wrong -
    if move == 0
        return nothing;
    end

    # the intention that was right equals the sign of the move: a Buy (1) before a rise, a Sell (-1) before a fall -
    right = sign(move); # 1 when the price rose, -1 when it fell

    # update the weights of each trader -
    for i ∈ eachindex(market.graph.followed)
        followed = market.graph.followed[i]; # the traders that i follows
        weights = market.graph.attention[i]; # i's weight on each of them, changed in place
        if isempty(followed) # a price-sensitive trader follows no one
            continue;
        end

        # shrink the weight of each followed trader who was wrong, a Hold included -
        for k ∈ eachindex(followed)
            if market.lastorders[followed[k]] != right
                weights[k] = weights[k] * (1.0 - η);
            end
        end

        # rescale the weights to i's total attention, then cap each weight at one. A trader whose weights are
        # all zero never looks, and keeps its weights -
        total = sum(weights);
        if total == 0.0
            continue;
        end
        for k ∈ eachindex(weights)
            weights[k] = weights[k] * market.attentiontotal[i] / total;
            if weights[k] > 1.0 # a weight is a chance of looking
                weights[k] = 1.0;
            end
        end
    end

    # return -
    return nothing;
end

# HeatedTank.jl
#
# A stirred tank with an electric heater, and the twenty sensors on it. A feed at 25 °C flows
# through the tank. The heater warms the tank wall, and the wall warms the liquid, so the liquid
# responds to the heater with a delay. The state of the tank is the vector s = [T, W]:
#   T   the temperature of the liquid (°C)
#   W   the temperature of the wall (°C)
#
# The control is the heater setting u, a number between 0 (off) and 1 (full power), held for one minute.

const FEED_TEMPERATURE = 25.0; # the temperature of the feed (°C)
const FLOW_RATE = 0.05; # the feed rate divided by the liquid volume (1/min)
const WALL_TO_LIQUID = 0.15; # the rate at which the wall warms the liquid (1/min)
const LIQUID_TO_WALL = 0.30; # the rate at which the liquid cools the wall (1/min)
const HEATER_RATE = 8.0; # the warming of the wall per unit of delivered power (°C/min)
const HEATER_LIMIT = 0.6; # above this setting, the heater delivers little additional power
const NUMBER_OF_TANK_SENSORS = 8; # the sensors that respond to the tank
const NUMBER_OF_BROKEN_SENSORS = 12; # the sensors that respond only to electrical interference

"""
    delivered_power(u::Float64) -> Float64

The power that the heater delivers at the setting `u`, as a fraction of its rated power. Up to the
setting `HEATER_LIMIT`, the heater delivers what we ask for. Above it, each additional unit of the
setting adds only one tenth of a unit of power.

### Arguments
- `u::Float64`: the heater setting, between `0` and `1`.

### Returns
- `Float64`: the delivered power, between `0` and `1`.
"""
function delivered_power(u::Float64)::Float64
    if u <= HEATER_LIMIT
        return u
    end
    return HEATER_LIMIT + 0.1 * (u - HEATER_LIMIT)
end

"""
    step_tank(s::Vector{Float64}, u::Float64; feed_temperature::Float64 = FEED_TEMPERATURE) -> Vector{Float64}

Advance the tank by one minute with a constant heater setting, with ten small Euler steps of the
two energy balances:

    dT/dt = FLOW_RATE (feed_temperature − T) + WALL_TO_LIQUID (W − T)
    dW/dt = HEATER_RATE ⋅ delivered_power(u) − LIQUID_TO_WALL (W − T)

### Arguments
- `s::Vector{Float64}`: the state `[T, W]` at the start of the minute (°C).
- `u::Float64`: the heater setting during the minute, between `0` and `1`.
- `feed_temperature::Float64`: the temperature of the feed during the minute (°C).

### Returns
- `Vector{Float64}`: the state `[T, W]` at the end of the minute (°C).
"""
function step_tank(s::Vector{Float64}, u::Float64; feed_temperature::Float64 = FEED_TEMPERATURE)::Vector{Float64}

    # initialize -
    (T, W) = s;
    h = 0.1; # the length of each small step (min)

    # main loop -
    for _ ∈ 1:10
        dT = FLOW_RATE * (feed_temperature - T) + WALL_TO_LIQUID * (W - T);
        dW = HEATER_RATE * delivered_power(u) - LIQUID_TO_WALL * (W - T);
        T += h * dT;
        W += h * dW;
    end
    return [T, W]
end

"""
    build_sensors(rng::AbstractRNG) -> NamedTuple

Draw the fixed properties of the twenty sensors. The first eight respond to a weighted average of
the liquid and wall temperatures. The last twelve have broken shields: each one responds to a
mixture of two interference signals, and not to the tank.

### Arguments
- `rng::AbstractRNG`: the random number generator.

### Returns
- `NamedTuple` with the fields:
  - `liquid_weights::Vector{Float64}`: the weight of the liquid temperature in each tank sensor. The wall gets the rest.
  - `gains::Vector{Float64}`: the signal of each tank sensor per °C.
  - `interference_weights::Matrix{Float64}`: the weights of the two interference signals, `12 × 2`.
"""
function build_sensors(rng::AbstractRNG)::NamedTuple
    liquid_weights = collect(range(0.0, 1.0, length = NUMBER_OF_TANK_SENSORS));
    gains = 0.05 .+ 0.05 .* rand(rng, NUMBER_OF_TANK_SENSORS);
    interference_weights = randn(rng, NUMBER_OF_BROKEN_SENSORS, 2);
    return (liquid_weights = liquid_weights, gains = gains, interference_weights = interference_weights)
end

"""
    read_sensors(rng::AbstractRNG, sensors::NamedTuple, s::Vector{Float64}) -> Vector{Float64}

Read all twenty sensors once. The two interference signals are new random numbers at every reading,
so a reading says nothing about the interference at the next one.

### Arguments
- `rng::AbstractRNG`: the random number generator.
- `sensors::NamedTuple`: the sensors from `build_sensors(...)`.
- `s::Vector{Float64}`: the state `[T, W]` of the tank (°C).

### Returns
- `Vector{Float64}`: the twenty readings.
"""
function read_sensors(rng::AbstractRNG, sensors::NamedTuple, s::Vector{Float64})::Vector{Float64}

    # the tank sensors, with a small reading error; the signal levels off at high temperatures -
    (T, W) = s;
    sensed = sensors.liquid_weights .* T .+ (1 .- sensors.liquid_weights) .* W; # °C
    tank_readings = 2 .* tanh.(sensors.gains .* (sensed .- 50.0) ./ 2) .+ 0.05 .* randn(rng, NUMBER_OF_TANK_SENSORS);

    # the broken sensors, with the same reading error -
    interference = randn(rng, 2); # new at every reading
    broken_readings = sensors.interference_weights * interference .+ 0.05 .* randn(rng, NUMBER_OF_BROKEN_SENSORS);
    return vcat(tank_readings, broken_readings)
end

"""
    simulate_runs(rng::AbstractRNG, sensors::NamedTuple; number_of_runs::Int = 100,
        minutes::Int = 60, largest_setting::Float64 = 0.6) -> NamedTuple

Simulate runs of the tank under random heater settings. Each run starts from random temperatures,
and holds each random setting for 5 to 15 minutes.

### Arguments
- `rng::AbstractRNG`: the random number generator.
- `sensors::NamedTuple`: the sensors from `build_sensors(...)`.
- `number_of_runs::Int`: the number of runs.
- `minutes::Int`: the length of each run (min).
- `largest_setting::Float64`: the largest heater setting in the runs.

### Returns
- `NamedTuple` with the fields:
  - `states::Array{Float64,3}`: the temperatures, `2 × (minutes + 1) × number_of_runs` (°C).
  - `readings::Array{Float32,3}`: the sensor readings, `20 × (minutes + 1) × number_of_runs`.
  - `controls::Array{Float32,2}`: the heater settings, `minutes × number_of_runs`.
"""
function simulate_runs(rng::AbstractRNG, sensors::NamedTuple; number_of_runs::Int = 100,
    minutes::Int = 60, largest_setting::Float64 = 0.6)::NamedTuple

    # initialize -
    number_of_sensors = NUMBER_OF_TANK_SENSORS + NUMBER_OF_BROKEN_SENSORS;
    states = zeros(2, minutes + 1, number_of_runs);
    readings = zeros(Float32, number_of_sensors, minutes + 1, number_of_runs);
    controls = zeros(Float32, minutes, number_of_runs);

    # main loop -
    for r ∈ 1:number_of_runs

        # start from random temperatures: the wall is up to 15 °C warmer than the liquid -
        T = 25.0 + 40.0 * rand(rng);
        s = [T, T + 15.0 * rand(rng)];
        states[:, 1, r] = s;
        readings[:, 1, r] = read_sensors(rng, sensors, s);

        # step through the run, and draw a new setting when the hold time is over -
        u = 0.0;
        minutes_left = 0;
        for k ∈ 1:minutes
            if minutes_left == 0
                u = largest_setting * rand(rng);
                minutes_left = rand(rng, 5:15);
            end
            minutes_left -= 1;
            s = step_tank(s, u);
            controls[k, r] = u;
            states[:, k + 1, r] = s;
            readings[:, k + 1, r] = read_sensors(rng, sensors, s);
        end
    end
    return (states = states, readings = readings, controls = controls)
end

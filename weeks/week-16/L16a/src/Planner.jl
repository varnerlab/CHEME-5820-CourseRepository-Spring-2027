# Planner.jl
#
# The planner of the L16a example. A plan is a list of heater settings, each held for a fixed number
# of minutes. The planner scores a plan with the trained JEPA alone, and never calls the tank.

"""
    hold_settings(plans::Matrix{Float64}, hold::Int) -> Matrix{Float32}

Turn plans into heater settings for every minute.

### Arguments
- `plans::Matrix{Float64}`: the plans, one per column. Each row is one held setting.
- `hold::Int`: how long each setting is held (min).

### Returns
- `Matrix{Float32}`: the settings, one row per minute and one column per plan.
"""
function hold_settings(plans::Matrix{Float64}, hold::Int)::Matrix{Float32}
    return Float32.(repeat(plans; inner = (hold, 1)))
end

"""
    predict_temperatures(model::MyJEPA, readout::Matrix{Float64}, x::Vector{Float32},
        U::Matrix{Float32}) -> Matrix{Float64}

Encode the sensor readings once, roll the embedding forward under every column of `U`, and read the
liquid temperature from each embedding.

### Arguments
- `model::MyJEPA`: the trained model.
- `readout::Matrix{Float64}`: the weights that map an embedding to the liquid and wall temperatures.
- `x::Vector{Float32}`: the sensor readings now.
- `U::Matrix{Float32}`: the heater settings, one row per minute and one column per plan.

### Returns
- `Matrix{Float64}`: the predicted liquid temperatures (°C), one row per minute and one column per plan.
"""
function predict_temperatures(model::MyJEPA, readout::Matrix{Float64}, x::Vector{Float32},
    U::Matrix{Float32})::Matrix{Float64}

    # initialize: every plan starts from the same embedding -
    (minutes, number_of_plans) = size(U);
    Z = repeat(model.encoder(reshape(x, :, 1)), 1, number_of_plans);
    temperatures = zeros(minutes, number_of_plans);

    # roll all the plans forward together -
    for k ∈ 1:minutes
        Z = predict_embedding(model, Z, U[k:k, :]);
        temperatures[k, :] = apply_readout(readout, Z)[1, :]; # row 1 is the liquid temperature
    end
    return temperatures
end

"""
    plan_cost(temperatures::Matrix{Float64}, target::Float64) -> Vector{Float64}

The cost of each plan: the mean squared distance between the predicted temperature and the target.

### Arguments
- `temperatures::Matrix{Float64}`: the predicted temperatures (°C), one column per plan.
- `target::Float64`: the target temperature (°C).

### Returns
- `Vector{Float64}`: the cost of each plan (°C²).
"""
function plan_cost(temperatures::Matrix{Float64}, target::Float64)::Vector{Float64}
    return vec(mean(abs2, temperatures .- target; dims = 1))
end

"""
    make_plan(rng::AbstractRNG, model::MyJEPA, readout::Matrix{Float64}, x::Vector{Float32},
        target::Float64; number_of_holds::Int = 8, hold::Int = 5, largest_setting::Float64 = 0.6,
        number_of_plans::Int = 500, number_of_elites::Int = 25, iterations::Int = 10) -> NamedTuple

Search for the plan with the lowest predicted cost with the cross-entropy method.

### Arguments
- `rng::AbstractRNG`: the random number generator.
- `model::MyJEPA`: the trained model.
- `readout::Matrix{Float64}`: the weights that map an embedding to the two temperatures.
- `x::Vector{Float32}`: the sensor readings now.
- `target::Float64`: the target liquid temperature (°C).
- `number_of_holds::Int`: the number of settings in a plan.
- `hold::Int`: how long each setting is held (min).
- `largest_setting::Float64`: the largest heater setting that a plan may use.
- `number_of_plans::Int`: the number of plans drawn in each iteration.
- `number_of_elites::Int`: the number of lowest-cost plans that set the next distribution.
- `iterations::Int`: the number of iterations.

### Returns
- `NamedTuple` with the fields:
  - `settings::Vector{Float64}`: the heater setting of the best plan in each minute.
  - `predicted::Vector{Float64}`: the predicted liquid temperature after each minute (°C).
  - `costs::Vector{Float64}`: the lowest cost found up to each iteration (°C²).
"""
function make_plan(rng::AbstractRNG, model::MyJEPA, readout::Matrix{Float64}, x::Vector{Float32},
    target::Float64; number_of_holds::Int = 8, hold::Int = 5, largest_setting::Float64 = 0.6,
    number_of_plans::Int = 500, number_of_elites::Int = 25, iterations::Int = 10)::NamedTuple

    # initialize: a wide distribution over the allowed settings -
    center = fill(largest_setting / 2, number_of_holds);
    spread = fill(largest_setting / 2, number_of_holds);
    best_plan = copy(center);
    best_cost = Inf;
    costs = zeros(iterations);

    # main loop -
    for i ∈ 1:iterations

        # draw plans, and move every setting into the allowed range -
        plans = clamp.(center .+ spread .* randn(rng, number_of_holds, number_of_plans), 0.0, largest_setting);

        # score every plan with the model -
        temperatures = predict_temperatures(model, readout, x, hold_settings(plans, hold));
        plan_costs = plan_cost(temperatures, target);

        # fit the distribution to the plans with the lowest costs -
        elites = plans[:, sortperm(plan_costs)[1:number_of_elites]];
        center = vec(mean(elites; dims = 2));
        spread = vec(std(elites; dims = 2));

        # keep the best plan so far -
        if minimum(plan_costs) < best_cost
            best_cost = minimum(plan_costs);
            best_plan = plans[:, argmin(plan_costs)];
        end
        costs[i] = best_cost;
    end

    # predict the temperatures of the best plan -
    U = hold_settings(reshape(best_plan, :, 1), hold);
    predicted = predict_temperatures(model, readout, x, U)[:, 1];
    return (settings = repeat(best_plan; inner = hold), predicted = predicted, costs = costs)
end

"""
    run_settings(s::Vector{Float64}, settings::Vector{Float64}, feed_temperatures::Vector{Float64}) -> Vector{Float64}

Apply a list of heater settings to the true tank, without looking at the sensors.

### Arguments
- `s::Vector{Float64}`: the starting state `[T, W]` (°C).
- `settings::Vector{Float64}`: the heater setting in each minute.
- `feed_temperatures::Vector{Float64}`: the feed temperature in each minute (°C).

### Returns
- `Vector{Float64}`: the true liquid temperature after each minute (°C).
"""
function run_settings(s::Vector{Float64}, settings::Vector{Float64}, feed_temperatures::Vector{Float64})::Vector{Float64}
    temperatures = zeros(length(settings));
    for k ∈ eachindex(settings)
        s = step_tank(s, settings[k]; feed_temperature = feed_temperatures[k]);
        temperatures[k] = s[1]; # the liquid temperature
    end
    return temperatures
end

"""
    run_with_replanning(rng::AbstractRNG, model::MyJEPA, readout::Matrix{Float64}, sensors::NamedTuple,
        s::Vector{Float64}, target::Float64, feed_temperatures::Vector{Float64}; hold::Int = 5,
        largest_setting::Float64 = 0.6) -> NamedTuple

Run the true tank with a new plan every `hold` minutes. Each time, read the sensors, make a plan,
apply only its first setting, and then plan again.

### Arguments
- `rng::AbstractRNG`: the random number generator, for the sensor noise and the search.
- `model::MyJEPA`: the trained model.
- `readout::Matrix{Float64}`: the weights that map an embedding to the two temperatures.
- `sensors::NamedTuple`: the sensors of the tank.
- `s::Vector{Float64}`: the starting state `[T, W]` (°C).
- `target::Float64`: the target liquid temperature (°C).
- `feed_temperatures::Vector{Float64}`: the feed temperature in each minute (°C). The planner never sees it.
- `hold::Int`: the time between plans (min).
- `largest_setting::Float64`: the largest heater setting that a plan may use.

### Returns
- `NamedTuple` with the fields:
  - `temperatures::Vector{Float64}`: the true liquid temperature after each minute (°C).
  - `settings::Vector{Float64}`: the heater setting in each minute.
"""
function run_with_replanning(rng::AbstractRNG, model::MyJEPA, readout::Matrix{Float64}, sensors::NamedTuple,
    s::Vector{Float64}, target::Float64, feed_temperatures::Vector{Float64}; hold::Int = 5,
    largest_setting::Float64 = 0.6)::NamedTuple

    # initialize -
    minutes = length(feed_temperatures);
    temperatures = zeros(minutes);
    settings = zeros(minutes);
    u = 0.0;

    # main loop -
    for k ∈ 1:minutes
        if mod(k - 1, hold) == 0 # time for a new plan
            x = Float32.(read_sensors(rng, sensors, s));
            plan = make_plan(rng, model, readout, x, target; hold = hold, largest_setting = largest_setting);
            u = plan.settings[1]; # keep only the first setting of the plan
        end
        s = step_tank(s, u; feed_temperature = feed_temperatures[k]);
        temperatures[k] = s[1];
        settings[k] = u;
    end
    return (temperatures = temperatures, settings = settings)
end

# ------------------------------------------------------------------------------------------------ #
# ChyllaHaaseReactor.jl: the Chylla-Haase semi-batch polymerization reactor, as a submodule of the
# course package.
#
# The reactor is a stirred tank of about 30 gallons with a cooling jacket and a coolant
# recirculation loop. An operator heats the reactor to a setpoint, feeds monomer over one or two
# intervals, and holds the reactor temperature within 0.6 K of that setpoint while the
# polymerization releases heat. The CHEME 5820 labs L13d, L14b, L14d, L15d, and L16b all simulate
# this reactor, so the course package holds one copy of it.
#
# The model is the temperature control benchmark of Chylla and Haase (1993), Computers and Chemical
# Engineering 17(3):257-264, with the corrigendum at 17(12):1213. This file follows the corrected
# reference model of Graichen, Hagenmeyer, and Zeitz (2005), Proceedings of the 44th IEEE Conference
# on Decision and Control and the European Control Conference, pages 3049-3054, which also sets the
# floor of 0.2 kW/(m^2 K) on the overall heat transfer coefficient. The empirical relations for the
# polymerization rate, the jacket heat transfer area, and the overall heat transfer coefficient come
# from Tables I to IV of Vasanthi, Pranavamoorthy, and Pappa (2013), Preprints of the 10th IFAC
# Symposium on Dynamics and Control of Process Systems, pages 300-306. The parameter values for both
# polymers, including the reactor geometry, come from Tables 3.1 to 3.3 of Nabi, Neural Model-Based
# Advanced Control of Chylla-Haase Reactor, PhD thesis, Liverpool John Moores University.
#
# The state of the reactor is the vector s = [mM, mP, T, Tj_out, Tj_in]:
#   mM      the mass of unreacted monomer in the reactor (kg)
#   mP      the mass of polymer in the reactor (kg)
#   T       the reactor temperature (K)
#   Tj_out  the temperature of the coolant leaving the jacket (K)
#   Tj_in   the temperature of the coolant entering the jacket (K)
#
# The plant measures the reactor temperature, the two coolant temperatures, the valve position, and
# the monomer feed rate. It does not measure the monomer and polymer masses, the conversion, the
# batch viscosity, the overall heat transfer coefficient, the reaction heat, the impurity of the
# monomer, or how fouled the reactor is. The benchmark papers estimate the reaction heat and the
# heat transfer coefficient with a Kalman filter.
#
# A notebook calls the functions with the module name in front, for example
#   ChyllaHaaseReactor.simulate(p; feed_schedule = f, minutes = 200.0),
# because the course package has its own simulate(...) and build(...) functions.
# ------------------------------------------------------------------------------------------------ #
module ChyllaHaaseReactor

using Random # AbstractRNG, rand, and randn, for the batch conditions and the sensor noise

# the functions and the type that a notebook calls -
export MyChyllaHaaseParameters, build_parameters, simulate, recipe_feed, sample_conditions,
    add_sensor_noise, scale_columns, unscale_columns, tolerance, setpoint;

# ------------------------------------------------------------------------------------------------ #
# Constants shared by every batch. The numbers come from Table II of Vasanthi and colleagues (2013)
# and Table 3.3 of Nabi.
# ------------------------------------------------------------------------------------------------ #
const GAS_CONSTANT = 8.314 # the gas constant (kJ/(kmol K))
const HEAT_LOSS_COEFFICIENT = 0.00567567 # the heat lost to the room per kelvin (kW/K)
const LOOP_TIME_CONSTANT = 40.2 # the time constant of the heating and cooling function (s)
const JACKET_DELAY = 22.8 # the transport delay of the cooling jacket (s)
const LOOP_DELAY = 15.0 # the transport delay of the recirculation loop (s)
const JACKET_PERIMETER = 1.594 # the perimeter of the jacket (m)
const REACTOR_BOTTOM_AREA = 0.193 # the area of the reactor bottom (m^2)
const JACKET_BOTTOM_AREA = 0.167 # the area of the jacket bottom (m^2)
const STEAM_TEMPERATURE = 449.82 # the temperature of the steam that heats the coolant (K)
const COOLANT_MASS = 21.455 # the mass of coolant in the jacket (kg)
const COOLANT_FLOW = 0.9412 # the mass flow of coolant around the loop (kg/s)
const COOLANT_HEAT_CAPACITY = 4.187 # the specific heat of the coolant (kJ/(kg K))
const MONOMER_HEAT_CAPACITY = 1.675 # the specific heat of the monomer (kJ/(kg K))
const POLYMER_HEAT_CAPACITY = 3.140 # the specific heat of the polymer (kJ/(kg K))
const WATER_HEAT_CAPACITY = 4.187 # the specific heat of the water charge (kJ/(kg K))
const MONOMER_DENSITY = 900.0 # the density of the monomer (kg/m^3)
const POLYMER_DENSITY = 1040.0 # the density of the polymer (kg/m^3)
const WATER_DENSITY = 1000.0 # the density of the water charge (kg/m^3)
const ACTIVATION_ENERGY = 29560.89 # the activation energy of the polymerization (kJ/kmol)
const VISCOSITY_FACTOR = 1000.0 # the factor on the viscosity in the rate law (m s/kg)
const VISCOSITY_EXPONENT = 0.4 # the exponent on the viscosity in the rate law
const VISCOSITY_TEMPERATURE = 2.3 # the exponent constant of the viscosity relation
const VISCOSITY_OFFSET = 1.563 # the offset of the viscosity relation
const VISCOSITY_SCALE = 555.556 # the temperature scale of the viscosity relation (K)
const FILM_FACTOR = 0.814 # the factor of the film heat transfer relation (kW/(m^2 K))
const FILM_EXPONENT = -5.13 # the exponent constant of the film heat transfer relation (m s/kg)
const HEAT_TRANSFER_FLOOR = 0.2 # the floor on the overall heat transfer coefficient (kW/(m^2 K))
const MONOMER_MOLAR_MASS = 106.0 # the molar mass of the monomer (kg/kmol)
const HEAT_OF_REACTION = -65593.2 # the heat of the polymerization (kJ/kmol of monomer)
const FOULING_FACTORS = [0.0, 0.176, 0.352, 0.528, 0.704] # the fouling of batches 1 to 5 (m^2 K/kW)
const REACTOR_VOLUME = 0.1136 # the working volume of the reactor, 30 gallons (m^3)
const HEAT_UP_MINUTES = 30.0 # the time the operator allows to heat the reactor (min)
const TOLERANCE = 0.6 # the tolerance the reactor temperature must hold (K)

"""
    mutable struct MyChyllaHaaseParameters

The parameters of one batch: the constants of the polymer, the geometry of the reactor, and the
four conditions that change from batch to batch.

### Fields
- `polymer`: `"A"` or `"B"`, the polymer this batch makes.
- `rate_constant`: the factor of the first-order rate law (1/s).
- `monomer_charge`: the mass of monomer in the reactor at the start (kg).
- `polymer_charge`: the mass of polymer in the reactor at the start (kg).
- `water_charge`: the mass of water in the reactor at the start (kg).
- `viscosity_factor`: the factor of the viscosity relation (kg/(m s)).
- `viscosity_fraction`: the exponent constant of the viscosity relation on the solid fraction.
- `largest_feed`: the largest monomer feed rate the pump delivers (kg/s).
- `setpoint`: the reactor temperature the operator holds during the feed (K).
- `impurity`: the factor on the reaction rate set by the impurity of the monomer, between `0.8`
  and `1.2`. It is fixed within a batch.
- `fouling`: the fouling of the reactor wall since the last cleaning (m^2 K/kW).
- `ambient_temperature`: the temperature of the room, which also sets the temperature of the
  monomer feed and of the reactor at the start (K).
- `inlet_temperature`: the temperature of the ice water that cools the coolant (K).
"""
mutable struct MyChyllaHaaseParameters

    # the polymer -
    polymer::String # "A" or "B"
    rate_constant::Float64 # the factor of the first-order rate law (1/s)

    # the charge -
    monomer_charge::Float64 # the monomer in the reactor at the start (kg)
    polymer_charge::Float64 # the polymer in the reactor at the start (kg)
    water_charge::Float64 # the water in the reactor at the start (kg)

    # the viscosity of this polymer -
    viscosity_factor::Float64 # the factor of the viscosity relation (kg/(m s))
    viscosity_fraction::Float64 # the exponent constant on the solid fraction

    # the recipe -
    largest_feed::Float64 # the largest monomer feed rate (kg/s)
    setpoint::Float64 # the reactor temperature held during the feed (K)

    # the conditions of this batch -
    impurity::Float64 # the factor on the reaction rate, between 0.8 and 1.2
    fouling::Float64 # the fouling of the reactor wall (m^2 K/kW)
    ambient_temperature::Float64 # the temperature of the room (K)
    inlet_temperature::Float64 # the temperature of the ice water (K)

    # empty constructor: new() makes parameters with no fields set; build_parameters(...) fills them in -
    function MyChyllaHaaseParameters()
        return new();
    end
end

"""
    build_parameters(; polymer, impurity, batch, season) -> MyChyllaHaaseParameters

Build the parameters of one batch. The constants of the polymer and the geometry of the reactor are
the same for every batch. The four conditions that change from batch to batch are the impurity of
the monomer, the fouling of the wall, and the two temperatures that the season sets.

### Arguments
- `polymer::String`: `"A"` or `"B"`, the polymer this batch makes. The default is `"B"`.
- `impurity::Float64`: the factor on the reaction rate, between `0.8` and `1.2`. The default
  is `1.0`.
- `batch::Int`: which batch this is since the last cleaning, from `1` to `5`. Batch `1` runs in a
  clean reactor. The default is `1`.
- `season::Symbol`: `:winter` or `:summer`, which sets the temperature of the room and of the ice
  water. The default is `:winter`.

### Returns
A `MyChyllaHaaseParameters` with every field set.

### Example
```julia
p = ChyllaHaaseReactor.build_parameters(polymer = "B", impurity = 1.1, batch = 3);
```
"""
function build_parameters(; polymer::String = "B", impurity::Float64 = 1.0, batch::Int = 1,
    season::Symbol = :winter)::MyChyllaHaaseParameters

    # check the polymer -
    if polymer != "A" && polymer != "B" # only two polymers have published constants
        throw(ArgumentError("polymer must be \"A\" or \"B\""));
    end

    # check the impurity -
    if impurity < 0.8 || impurity > 1.2 # the published range
        throw(ArgumentError("impurity must be between 0.8 and 1.2"));
    end

    # check the batch number -
    if batch < 1 || batch > 5 # the reactor is cleaned after the fifth batch
        throw(ArgumentError("batch must be between 1 and 5"));
    end

    # check the season -
    if season != :winter && season != :summer # only two seasons have published temperatures
        throw(ArgumentError("season must be :winter or :summer"));
    end

    # build the parameters, and fill in the fields that both polymers share -
    p = MyChyllaHaaseParameters(); # every field is empty until it is set below
    p.polymer = polymer; # the polymer of this batch
    p.monomer_charge = 0.0; # the reactor starts with no monomer in it
    p.water_charge = polymer == "A" ? 42.750 : 42.010; # the water charge of this polymer (kg)
    p.polymer_charge = polymer == "A" ? 11.227 : 11.010; # the polymer charge of this polymer (kg)
    p.rate_constant = polymer == "A" ? 55.0 : 20.0; # the rate factor of this polymer (1/s)
    p.viscosity_factor = polymer == "A" ? 5.2e-5 : 3.2e-5; # the viscosity factor (kg/(m s))
    p.viscosity_fraction = polymer == "A" ? 16.4 : 19.1; # the exponent constant on the solid fraction
    p.largest_feed = polymer == "A" ? 7.560e-3 : 6.048e-3; # the largest feed rate (kg/s)
    p.setpoint = polymer == "A" ? 355.382 : 353.160; # the temperature held during the feed (K)

    # fill in the conditions of this batch -
    p.impurity = impurity; # the factor on the reaction rate
    p.fouling = FOULING_FACTORS[batch]; # the fouling of the wall after this many batches
    p.ambient_temperature = season == :winter ? 280.38 : 305.38; # the temperature of the room (K)
    p.inlet_temperature = season == :winter ? 278.71 : 294.26; # the temperature of the ice water (K)

    # return -
    return p;
end

"""
    setpoint(p::MyChyllaHaaseParameters, minutes::Float64) -> Float64

The reactor temperature the operator asks for at this many minutes into the batch. The operator
raises the temperature from the room to the setpoint of the polymer over the first 30 minutes, and
holds the setpoint after that. The rise follows a smooth polynomial that leaves the room
temperature and reaches the setpoint with no slope and no curvature at either end, so that the
reactor settles at the setpoint without overshooting it. Graichen, Hagenmeyer, and Zeitz (2005) ask
for a sufficiently smooth trajectory here for the same reason.

### Arguments
- `p::MyChyllaHaaseParameters`: the parameters of this batch.
- `minutes::Float64`: the time since the start of the batch (min).

### Returns
The reactor temperature asked for at that time (K).
"""
function setpoint(p::MyChyllaHaaseParameters, minutes::Float64)::Float64

    # during the heat-up the operator follows the smooth polynomial from the room to the setpoint -
    if minutes < HEAT_UP_MINUTES # still heating the reactor
        fraction = minutes / HEAT_UP_MINUTES; # how far through the heat-up we are
        smooth = fraction^3 * (10.0 - 15.0 * fraction + 6.0 * fraction^2); # flat at both ends
        return p.ambient_temperature + smooth * (p.setpoint - p.ambient_temperature);
    end

    # after the heat-up the operator asks for the setpoint of the polymer -
    return p.setpoint;
end

"""
    tolerance() -> Float64

The tolerance the reactor temperature must hold around the setpoint during the feed, which Chylla
and Haase set at 0.6 K.

### Returns
The tolerance (K).
"""
tolerance() = TOLERANCE;

"""
    recipe_feed(p::MyChyllaHaaseParameters; minutes::Int = 200) -> Vector{Float64}

The monomer feed rate of the published recipe, one value for each minute of the batch. The recipe
for polymer A feeds from minute 30 to minute 100. The recipe for polymer B feeds from minute 30 to
minute 90 and again from minute 120 to minute 160, with a hold between the two feeds.

### Arguments
- `p::MyChyllaHaaseParameters`: the parameters of this batch.
- `minutes::Int`: how many minutes the batch runs. The default is `200`.

### Returns
A vector of `minutes` feed rates (kg/s). Entry `k` is the rate held during minute `k`.

### Example
```julia
f = ChyllaHaaseReactor.recipe_feed(p);
```
"""
function recipe_feed(p::MyChyllaHaaseParameters; minutes::Int = 200)::Vector{Float64}

    # check -
    if minutes < 1 # at least one minute
        throw(ArgumentError("minutes must be at least 1"));
    end

    # the feed intervals of this polymer, as whole minutes since the start of the batch -
    if p.polymer == "A" # one feed interval
        intervals = [(30, 100)];
    else # two feed intervals, with a hold between them
        intervals = [(30, 90), (120, 160)];
    end

    # each minute: feed at the largest rate inside an interval, and not at all outside one -
    feed = zeros(minutes); # filled below
    for k ∈ 1:minutes # each minute of the batch
        for (first_minute, last_minute) ∈ intervals # each feed interval
            if k > first_minute && k <= last_minute # minute k falls inside this interval
                feed[k] = p.largest_feed; # the pump runs at its largest rate
            end
        end
    end

    # return -
    return feed;
end

"""
    sample_conditions(rng::AbstractRNG, number_of_batches::Int) -> Matrix{Float64}

Draw the conditions of a series of batches. Each row holds the impurity of the monomer, which is
uniform between 0.8 and 1.2, the batch number since the last cleaning, which cycles from 1 to 5, and
the season, which is 1 for winter and 2 for summer and is drawn with equal probability.

### Arguments
- `rng::AbstractRNG`: the random number generator the draws come from.
- `number_of_batches::Int`: how many batches to draw.

### Returns
A matrix with `number_of_batches` rows and three columns: the impurity, the batch number, and
the season.

### Example
```julia
conditions = ChyllaHaaseReactor.sample_conditions(Xoshiro(5820), 300);
```
"""
function sample_conditions(rng::AbstractRNG, number_of_batches::Int)::Matrix{Float64}

    # check -
    if number_of_batches < 1 # at least one batch
        throw(ArgumentError("number_of_batches must be at least 1"));
    end

    # draw batch by batch, and within a batch in the column order -
    conditions = zeros(number_of_batches, 3); # filled below
    for i ∈ 1:number_of_batches # each batch
        conditions[i, 1] = 0.8 + 0.4 * rand(rng); # the impurity, uniform between 0.8 and 1.2
        conditions[i, 2] = mod(i - 1, 5) + 1; # the batch number since the last cleaning
        conditions[i, 3] = rand(rng) < 0.5 ? 1.0 : 2.0; # 1 is winter and 2 is summer
    end

    # return -
    return conditions;
end

# ------------------------------------------------------------------------------------------------ #
# The empirical relations. These are the relations of Table III of Vasanthi and colleagues (2013).
# ------------------------------------------------------------------------------------------------ #

"""
    viscosity(p::MyChyllaHaaseParameters, solid_fraction::Float64, temperature::Float64) -> Float64

The viscosity of the batch, which rises with the fraction of the batch that is solid and falls with
the temperature.

### Arguments
- `p::MyChyllaHaaseParameters`: the parameters of this batch.
- `solid_fraction::Float64`: the fraction of the batch mass that is polymer.
- `temperature::Float64`: the temperature at which to evaluate the viscosity (K).

### Returns
The viscosity (kg/(m s)).
"""
function viscosity(p::MyChyllaHaaseParameters, solid_fraction::Float64, temperature::Float64)::Float64

    # the factor that rises with the solid fraction -
    solid_term = exp(p.viscosity_fraction * solid_fraction);

    # the factor that falls with the temperature -
    temperature_term = 10.0^(VISCOSITY_TEMPERATURE * (VISCOSITY_SCALE / temperature - VISCOSITY_OFFSET));

    # return -
    return p.viscosity_factor * solid_term * temperature_term;
end

"""
    heating_function(p, valve, jacket_inlet) -> Float64

The heating and cooling function of the split-range valve. A valve position below 50 percent lets
ice water into the recirculation loop, a position above 50 percent injects steam, and a position of
exactly 50 percent does neither.

### Arguments
- `p::MyChyllaHaaseParameters`: the parameters of this batch.
- `valve::Float64`: the valve position (percent).
- `jacket_inlet::Float64`: the temperature of the coolant entering the jacket (K).

### Returns
The temperature change the valve drives (K).
"""
function heating_function(p::MyChyllaHaaseParameters, valve::Float64, jacket_inlet::Float64)::Float64

    # below the middle the valve cools, and the further below, the harder it cools -
    if valve < 50.0 # ice water enters the loop
        return 0.8 * 30.0^(-valve / 50.0) * (p.inlet_temperature - jacket_inlet);
    end

    # above the middle the valve heats, and the further above, the harder it heats -
    if valve > 50.0 # steam enters the loop
        return 0.15 * 30.0^(valve / 50.0 - 2.0) * (STEAM_TEMPERATURE - jacket_inlet);
    end

    # at the middle the valve neither heats nor cools -
    return 0.0;
end

# ------------------------------------------------------------------------------------------------ #
# The simulation.
# ------------------------------------------------------------------------------------------------ #

"""
    simulate(p::MyChyllaHaaseParameters; feed_schedule, minutes, Δt_save, Δt, gain, reset) -> NamedTuple

Run one batch. A cascade of two proportional-integral controllers holds the reactor temperature at
the setpoint: the first sets a temperature for the cooling jacket, and the second moves the valve to
reach it. The caller supplies the monomer feed rate.

The simulation steps the five states with explicit Euler. Two ring buffers carry the transport
delays of the jacket and of the recirculation loop.

### Arguments
- `p::MyChyllaHaaseParameters`: the parameters of this batch.
- `feed_schedule::Vector{Float64}`: the monomer feed rate held during each minute of the batch
  (kg/s). The default is the published recipe of this polymer.
- `minutes::Float64`: how many minutes the batch runs. The default is `200.0`.
- `Δt_save::Float64`: how often to save the signals (min). The default is `1.0`.
- `Δt::Float64`: the step of the integration (s). The default is `0.5`.
- `gain::Float64`: the proportional gain of the controller that sets the jacket temperature. The
  default is `16.0`, which is the value that holds the reactor temperature closest to the setpoint
  over both polymers, all five batches, both seasons, and the whole range of the impurity.
- `reset::Float64`: the integral gain of that controller. The default is `0.05`.

### Returns
A named tuple of the saved signals, each a vector with one entry per saved time:
- `minutes`: the time since the start of the batch (min).
- `T`: the reactor temperature (K).
- `jacket_inlet`, `jacket_outlet`: the coolant temperatures entering and leaving the jacket (K).
- `valve`: the valve position (percent).
- `feed`: the monomer feed rate (kg/s).
- `setpoint`: the reactor temperature the operator asked for (K).
- `monomer`, `polymer`: the masses of monomer and polymer in the reactor (kg).
- `conversion`: the fraction of the monomer fed so far that has reacted.
- `reaction_heat`: the heat the reaction releases (kW).
- `heat_transfer`: the overall heat transfer coefficient (kW/(m^2 K)).
- `viscosity`: the viscosity of the batch (kg/(m s)).

The plant measures only the first six of these signals.

### Example
```julia
p = ChyllaHaaseReactor.build_parameters(polymer = "B", batch = 2);
run = ChyllaHaaseReactor.simulate(p; feed_schedule = ChyllaHaaseReactor.recipe_feed(p));
```
"""
function simulate(p::MyChyllaHaaseParameters; feed_schedule::Union{Nothing, Vector{Float64}} = nothing,
    minutes::Float64 = 200.0, Δt_save::Float64 = 1.0, Δt::Float64 = 0.5, gain::Float64 = 16.0,
    reset::Float64 = 0.05)::NamedTuple

    # check the length of the batch -
    if minutes <= 0.0 # at least some time
        throw(ArgumentError("minutes must be greater than zero"));
    end

    # check the step of the integration -
    if Δt <= 0.0 # a step forward in time
        throw(ArgumentError("Δt must be greater than zero"));
    end

    # the feed schedule: the published recipe unless the caller gives one -
    feed = feed_schedule === nothing ? recipe_feed(p; minutes = ceil(Int, minutes)) : feed_schedule;
    if length(feed) < ceil(Int, minutes) # one feed rate for each minute of the batch
        throw(ArgumentError("feed_schedule must have one entry for each minute of the batch"));
    end

    # check that the batch fits in the reactor. The pump delivers each rate for one minute, and
    # every kilogram of monomer ends up as a kilogram of polymer -
    scheduled = 60.0 * sum(feed[k] for k ∈ 1:ceil(Int, minutes)); # the monomer the schedule delivers (kg)
    charge_volume = p.polymer_charge / POLYMER_DENSITY + p.water_charge / WATER_DENSITY; # the charge (m^3)
    if charge_volume + scheduled / POLYMER_DENSITY > REACTOR_VOLUME # the batch would overflow
        largest = (REACTOR_VOLUME - charge_volume) * POLYMER_DENSITY; # the monomer that still fits (kg)
        throw(ArgumentError("the feed schedule delivers $(round(scheduled, digits = 1)) kg of monomer, " *
            "and the reactor holds $(round(largest, digits = 1)) kg on top of the charge"));
    end

    # the states at the start of the batch: no monomer, the polymer and water charges, and
    # everything at the temperature of the room -
    monomer = p.monomer_charge; # the monomer in the reactor (kg)
    polymer = p.polymer_charge; # the polymer in the reactor (kg)
    temperature = p.ambient_temperature; # the reactor temperature (K)
    jacket_outlet = p.ambient_temperature; # the coolant leaving the jacket (K)
    jacket_inlet = p.ambient_temperature; # the coolant entering the jacket (K)

    # the ring buffers that carry the two transport delays -
    jacket_steps = round(Int, JACKET_DELAY / Δt); # how many steps the jacket delays the coolant
    loop_steps = round(Int, LOOP_DELAY / Δt); # how many steps the loop delays the coolant
    delayed_inlet = fill(jacket_inlet, jacket_steps + 1); # the inlet temperatures of the last steps
    delayed_outlet = fill(jacket_outlet, loop_steps + 1); # the outlet temperatures of the last steps

    # the integral terms of the two controllers -
    master_integral = 0.0; # the integral term of the controller that sets the jacket temperature
    slave_integral = 0.0; # the integral term of the controller that moves the valve

    # how many steps to take, and how often to save -
    number_of_steps = round(Int, minutes * 60.0 / Δt); # the steps of the whole batch
    save_every = round(Int, Δt_save * 60.0 / Δt); # the steps between saves
    number_of_saves = div(number_of_steps, save_every) + 1; # the saved times, counting the start

    # the saved signals -
    saved_minutes = zeros(number_of_saves); saved_temperature = zeros(number_of_saves);
    saved_inlet = zeros(number_of_saves); saved_outlet = zeros(number_of_saves);
    saved_valve = zeros(number_of_saves); saved_feed = zeros(number_of_saves);
    saved_setpoint = zeros(number_of_saves); saved_monomer = zeros(number_of_saves);
    saved_polymer = zeros(number_of_saves); saved_conversion = zeros(number_of_saves);
    saved_heat = zeros(number_of_saves); saved_transfer = zeros(number_of_saves);
    saved_viscosity = zeros(number_of_saves);
    fed_so_far = 0.0; # the monomer the pump has delivered (kg)
    next_save = 1; # which save comes next

    # step the batch -
    for step ∈ 1:(number_of_steps + 1)

        # where we are in the batch -
        elapsed = (step - 1) * Δt; # the time since the start (s)
        elapsed_minutes = elapsed / 60.0; # the time since the start (min)
        this_minute = min(length(feed), floor(Int, elapsed_minutes) + 1); # which minute of the feed schedule
        feed_rate = feed[this_minute]; # the monomer the pump delivers this minute (kg/s)
        asked_for = setpoint(p, elapsed_minutes); # the temperature the operator asks for (K)

        # the rate of the polymerization, and the heat it releases -
        batch_mass = monomer + polymer + p.water_charge; # the mass in the reactor (kg)
        solid_fraction = polymer / batch_mass; # the fraction of that mass that is polymer
        batch_viscosity = viscosity(p, solid_fraction, temperature); # the viscosity (kg/(m s))
        rate_factor = p.rate_constant * exp(-ACTIVATION_ENERGY / (GAS_CONSTANT * temperature)) *
            (VISCOSITY_FACTOR * batch_viscosity)^VISCOSITY_EXPONENT; # the first-order rate constant (1/s)
        reaction_rate = p.impurity * rate_factor * monomer; # the monomer that reacts (kg/s)
        reaction_heat = -(HEAT_OF_REACTION / MONOMER_MOLAR_MASS) * reaction_rate; # the heat released (kW)

        # the heat transfer through the jacket wall -
        jacket_mean = 0.5 * (jacket_inlet + jacket_outlet); # the mean coolant temperature (K)
        wall_temperature = 0.5 * (temperature + jacket_mean); # the temperature of the wall (K)
        wall_viscosity = viscosity(p, solid_fraction, wall_temperature); # the viscosity at the wall
        film_coefficient = FILM_FACTOR * exp(FILM_EXPONENT * wall_viscosity); # the film coefficient
        overall_coefficient = max(1.0 / (1.0 / film_coefficient + p.fouling), HEAT_TRANSFER_FLOOR);
        wetted_volume = monomer / MONOMER_DENSITY + polymer / POLYMER_DENSITY +
            p.water_charge / WATER_DENSITY; # the volume the batch fills (m^3)
        transfer_area = wetted_volume * (JACKET_PERIMETER / REACTOR_BOTTOM_AREA) + JACKET_BOTTOM_AREA;

        # the cascade of two controllers: the first sets a temperature for the jacket -
        error = asked_for - temperature; # how far below the asked-for temperature we are (K)
        master_integral = clamp(master_integral + reset * error, -30.0, 30.0); # the integral term
        jacket_target = clamp(p.setpoint + gain * error + master_integral, 275.0, 380.0); # the target (K)

        # the second controller moves the valve to reach that temperature -
        jacket_error = jacket_target - jacket_mean; # how far below the target the jacket is (K)
        slave_integral = clamp(slave_integral + 0.05 * jacket_error, -50.0, 50.0); # the integral term
        valve = clamp(50.0 + 10.0 * jacket_error + slave_integral, 0.0, 100.0); # the valve (percent)
        # save the signals of this step, if this is a saved time -
        if next_save <= number_of_saves && mod(step - 1, save_every) == 0
            saved_minutes[next_save] = elapsed_minutes; saved_temperature[next_save] = temperature;
            saved_inlet[next_save] = jacket_inlet; saved_outlet[next_save] = jacket_outlet;
            saved_feed[next_save] = feed_rate; saved_setpoint[next_save] = asked_for;
            saved_monomer[next_save] = monomer; saved_polymer[next_save] = polymer;
            saved_heat[next_save] = reaction_heat; saved_transfer[next_save] = overall_coefficient;
            saved_viscosity[next_save] = batch_viscosity;
            saved_conversion[next_save] = fed_so_far > 0.0 ?
                (fed_so_far - monomer) / fed_so_far : 0.0; # the fraction of the feed that has reacted
            saved_valve[next_save] = valve;
            next_save += 1;
        end

        # the last step only saves; it does not step the states forward -
        if step > number_of_steps
            break;
        end

        # the heat capacity of the batch -
        heat_capacity = monomer * MONOMER_HEAT_CAPACITY + polymer * POLYMER_HEAT_CAPACITY +
            p.water_charge * WATER_HEAT_CAPACITY; # the heat the batch holds per kelvin (kJ/K)

        # the five rates of change -
        monomer_rate = feed_rate - reaction_rate; # the monomer balance (kg/s)
        polymer_rate = reaction_rate; # the polymer balance (kg/s)
        temperature_rate = (feed_rate * MONOMER_HEAT_CAPACITY * (p.ambient_temperature - temperature) -
            overall_coefficient * transfer_area * (temperature - jacket_mean) -
            HEAT_LOSS_COEFFICIENT * (temperature - p.ambient_temperature) + reaction_heat) /
            heat_capacity; # the energy balance of the reactor (K/s)
        outlet_rate = (COOLANT_FLOW * COOLANT_HEAT_CAPACITY * (delayed_inlet[end] - jacket_outlet) +
            overall_coefficient * transfer_area * (temperature - jacket_mean)) /
            (COOLANT_MASS * COOLANT_HEAT_CAPACITY); # the energy balance of the jacket (K/s)
        inlet_rate = outlet_rate + (delayed_outlet[end] - jacket_inlet) / LOOP_TIME_CONSTANT +
            heating_function(p, valve, jacket_inlet) / LOOP_TIME_CONSTANT; # the recirculation loop (K/s)

        # step the five states forward -
        monomer += Δt * monomer_rate;
        polymer += Δt * polymer_rate;
        temperature += Δt * temperature_rate;
        jacket_outlet += Δt * outlet_rate;
        jacket_inlet += Δt * inlet_rate;
        fed_so_far += Δt * feed_rate; # the monomer the pump has delivered so far (kg)

        # move the two ring buffers forward one step -
        pushfirst!(delayed_inlet, jacket_inlet); pop!(delayed_inlet);
        pushfirst!(delayed_outlet, jacket_outlet); pop!(delayed_outlet);
    end

    # return -
    return (minutes = saved_minutes, T = saved_temperature, jacket_inlet = saved_inlet,
        jacket_outlet = saved_outlet, valve = saved_valve, feed = saved_feed,
        setpoint = saved_setpoint, monomer = saved_monomer, polymer = saved_polymer,
        conversion = saved_conversion, reaction_heat = saved_heat, heat_transfer = saved_transfer,
        viscosity = saved_viscosity);
end

"""
    add_sensor_noise(M::Matrix{Float64}, rng::AbstractRNG; sd::Float64 = 0.05) -> Matrix{Float64}

Add the noise of the plant's sensors to a matrix of measurements. Each entry gets an error of the
same size, because the temperature sensors of the plant read in kelvin.

### Arguments
- `M::Matrix{Float64}`: the measurements, one row per saved time and one column per signal.
- `rng::AbstractRNG`: the random number generator the errors come from.
- `sd::Float64`: the standard deviation of the error on each entry, in the units of that column.
  The default is `0.05`.

### Returns
A matrix the same size as `M`, with an error added to each entry.
"""
function add_sensor_noise(M::Matrix{Float64}, rng::AbstractRNG; sd::Float64 = 0.05)::Matrix{Float64}

    # initialize -
    (number_of_rows, number_of_columns) = size(M); # the size of M
    noisy = zeros(number_of_rows, number_of_columns); # the noisy measurements, filled below

    # each entry, row by row -
    for k ∈ 1:number_of_rows # each saved time
        for j ∈ 1:number_of_columns # each signal
            noisy[k, j] = M[k, j] + sd * randn(rng); # an error of the size sd
        end
    end

    # return -
    return noisy;
end

"""
    scale_columns(M, lower, upper) -> Matrix{Float64}

Scale each column of a matrix to the range zero to one, using the bounds the caller gives. A column
whose bounds are equal stays at zero.

### Arguments
- `M::AbstractMatrix{<:Real}`: the matrix to scale, one row per saved time and one column per signal.
- `lower::Vector{Float64}`: the lower bound of each column.
- `upper::Vector{Float64}`: the upper bound of each column.

### Returns
A matrix the same size as `M`, with each column scaled.
"""
function scale_columns(M::AbstractMatrix{<:Real}, lower::Vector{Float64},
    upper::Vector{Float64})::Matrix{Float64}

    # initialize -
    (number_of_rows, number_of_columns) = size(M); # the size of M
    scaled = zeros(number_of_rows, number_of_columns); # the scaled matrix, filled below

    # each column: subtract its lower bound, and divide by its range -
    for j ∈ 1:number_of_columns # each column
        width = upper[j] - lower[j]; # the range of column j
        if width > 0.0 # a column with a range; a column without one stays zero
            for k ∈ 1:number_of_rows # each row
                scaled[k, j] = (M[k, j] - lower[j]) / width; # entry (k, j) as a fraction of the range
            end
        end
    end

    # return -
    return scaled;
end

"""
    unscale_columns(M, lower, upper) -> Matrix{Float64}

Undo the scaling of `scale_columns(...)`, so that a scaled matrix reads in the units of the signals
again.

### Arguments
- `M::AbstractMatrix{<:Real}`: the scaled matrix.
- `lower::Vector{Float64}`: the lower bound of each column.
- `upper::Vector{Float64}`: the upper bound of each column.

### Returns
A matrix the same size as `M`, with each column in the units of that signal.
"""
function unscale_columns(M::AbstractMatrix{<:Real}, lower::Vector{Float64},
    upper::Vector{Float64})::Matrix{Float64}

    # initialize -
    (number_of_rows, number_of_columns) = size(M); # the size of M
    unscaled = zeros(number_of_rows, number_of_columns); # the unscaled matrix, filled below

    # each column: multiply by its range, and add its lower bound -
    for j ∈ 1:number_of_columns # each column
        width = upper[j] - lower[j]; # the range of column j
        for k ∈ 1:number_of_rows # each row
            unscaled[k, j] = M[k, j] * width + lower[j]; # entry (k, j) in the units of column j
        end
    end

    # return -
    return unscaled;
end

end

# ------------------------------------------------------------------------------------------------ #
# FedBatchBioreactor.jl: a fed-batch bioreactor of Chinese hamster ovary (CHO) cells that make a
# monoclonal antibody, as a submodule of the course package.
#
# The code comes from the bioreactor lab of CHEME 5800 L15d. The CHEME 5820 labs L13d, L14d, L15d,
# and L16b all simulate this reactor, so the course package holds one copy of it. Two additions to
# the CHEME 5800 code: each run also returns its feed rate, and a second simulate(...) method follows
# a prescribed hourly feed schedule in place of the feed policy.
#
# The state of the reactor is the vector s = [V, X, Glc, Gln, P, Lac, Amm]:
#   V    the volume of the culture (L)
#   X    the concentration of living cells (gDW/L, grams of dry cell weight per liter)
#   Glc  the glucose concentration (mM), the main source of carbon and energy
#   Gln  the glutamine concentration (mM), the main source of nitrogen
#   P    the antibody concentration, the titer (mg/L)
#   Lac  the lactate concentration (mM), a byproduct made from glucose
#   Amm  the ammonia concentration (mM), a byproduct made from glutamine
#
# A pump adds a feed of concentrated glucose and glutamine. The feed policy has three numbers: the
# pump runs at the rate F_max when glucose falls below Glc_min, and stops when glucose rises above
# Glc_max. The kinetics follow Xing et al. (2010), Biotechnology Progress 26(1):208-219,
# with a larger glucose saturation constant K_glc, so that the growth rate depends on the feed policy.
#
# A notebook calls the functions with the module name in front, for example
#   FedBatchBioreactor.simulate(p; s₀ = s₀, t_final = 336.0, Δt_save = 1.0),
# because the course package has its own simulate(...) and build(...) functions.
# ------------------------------------------------------------------------------------------------ #
module FedBatchBioreactor

import OrdinaryDiffEqTsit5 # ODEProblem, Tsit5, ContinuousCallback, CallbackSet, solve, and ReturnCode; we call them by their full names
using Random # AbstractRNG, rand, and randn, for the feed policies and the assay noise

# the functions and the type that a notebook calls -
export MyFedBatchParameters, build_parameters, simulate, sample_policies, add_assay_noise, scale_columns, unscale_columns;

"""
    mutable struct MyFedBatchParameters

The parameters of the fed-batch reactor: the kinetic constants, the yields, the feed concentrations,
and the feed policy. The simulation also stores the state of the pump and every time it switched.

### Fields
- `μ_max`: the largest specific growth rate (1/h).
- `K_glc`, `K_gln`: the glucose and glutamine saturation constants of growth (mM).
- `KI_lac`, `KI_amm`: the lactate and ammonia constants of growth inhibition (mM).
- `k_d`: the largest specific death rate (1/h).
- `KD_lac`, `KD_amm`: the lactate and ammonia saturation constants of death (mM).
- `α_P`: the antibody made per gram of new cells (mg/gDW).
- `β_P`: the antibody made per gram of cells per hour, whether or not they grow (mg/gDW/h).
- `Y_X_glc`, `Y_X_gln`: the cells made per mmol of glucose and of glutamine taken up (gDW/mmol).
- `Y_lac_glc`: the lactate made per mmol of glucose taken up (mmol/mmol).
- `Y_amm_gln`: the ammonia made per mmol of glutamine taken up (mmol/mmol).
- `Glc_feed`, `Gln_feed`: the glucose and glutamine concentrations of the feed (mM).
- `F_max`: the feed rate while the pump runs (L/h).
- `Glc_min`: the glucose concentration below which the pump starts (mM).
- `Glc_max`: the glucose concentration above which the pump stops (mM).
- `pump`: `1.0` while the pump runs and `0.0` while it is stopped.
- `switch_times`: the times at which the pump switched during the last simulation (h).
- `switch_states`: the pump state after each switch, `1.0` (started) or `0.0` (stopped).
"""
mutable struct MyFedBatchParameters

    # growth and death -
    μ_max::Float64 # the largest specific growth rate (1/h)
    K_glc::Float64 # the glucose saturation constant of growth (mM)
    K_gln::Float64 # the glutamine saturation constant of growth (mM)
    KI_lac::Float64 # the lactate constant of growth inhibition (mM)
    KI_amm::Float64 # the ammonia constant of growth inhibition (mM)
    k_d::Float64 # the largest specific death rate (1/h)
    KD_lac::Float64 # the lactate saturation constant of death (mM)
    KD_amm::Float64 # the ammonia saturation constant of death (mM)

    # antibody production -
    α_P::Float64 # the antibody made per gram of new cells (mg/gDW)
    β_P::Float64 # the antibody made per gram of cells per hour (mg/gDW/h)

    # yields -
    Y_X_glc::Float64 # the cells made per mmol of glucose (gDW/mmol)
    Y_X_gln::Float64 # the cells made per mmol of glutamine (gDW/mmol)
    Y_lac_glc::Float64 # the lactate made per mmol of glucose (mmol/mmol)
    Y_amm_gln::Float64 # the ammonia made per mmol of glutamine (mmol/mmol)

    # the feed -
    Glc_feed::Float64 # the glucose concentration of the feed (mM)
    Gln_feed::Float64 # the glutamine concentration of the feed (mM)

    # the feed policy -
    F_max::Float64 # the feed rate while the pump runs (L/h)
    Glc_min::Float64 # the pump starts when glucose falls below this concentration (mM)
    Glc_max::Float64 # the pump stops when glucose rises above this concentration (mM)

    # the pump during a simulation -
    pump::Float64 # 1.0 while the pump runs, 0.0 while it is stopped
    switch_times::Vector{Float64} # the times at which the pump switched (h)
    switch_states::Vector{Float64} # the pump state after each switch

    # empty constructor: new() makes parameters with no fields set; build_parameters(...) fills them in -
    function MyFedBatchParameters()
        return new();
    end
end

"""
    build_parameters(; F_max::Float64, Glc_min::Float64, Glc_max::Float64) -> MyFedBatchParameters

Build the parameters of the reactor for one feed policy. The kinetic constants and the yields are
the same for every policy. The pump starts stopped.

### Arguments
- `F_max::Float64`: the feed rate while the pump runs (L/h).
- `Glc_min::Float64`: the pump starts when glucose falls below this concentration (mM).
- `Glc_max::Float64`: the pump stops when glucose rises above this concentration (mM).

### Returns
A `MyFedBatchParameters` with every field set.

### Example
```julia
p = FedBatchBioreactor.build_parameters(F_max = 0.2, Glc_min = 3.0, Glc_max = 20.0);
```
"""
function build_parameters(; F_max::Float64, Glc_min::Float64, Glc_max::Float64)::MyFedBatchParameters

    # make an empty set of parameters -
    p = MyFedBatchParameters();

    # growth and death (Xing et al. 2010, with a larger K_glc) -
    p.μ_max = 0.029; # the largest specific growth rate (1/h)
    p.K_glc = 5.0; # the glucose saturation constant of growth (mM)
    p.K_gln = 0.05; # the glutamine saturation constant of growth (mM)
    p.KI_lac = 43.0; # the lactate constant of growth inhibition (mM)
    p.KI_amm = 6.5; # the ammonia constant of growth inhibition (mM)
    p.k_d = 0.016; # the largest specific death rate (1/h)
    p.KD_lac = 45.8; # the lactate saturation constant of death (mM)
    p.KD_amm = 6.5; # the ammonia saturation constant of death (mM)

    # antibody production -
    p.α_P = 100.0; # the antibody made per gram of new cells (mg/gDW)
    p.β_P = 5.0; # the antibody made per gram of cells per hour (mg/gDW/h)

    # yields -
    p.Y_X_glc = 0.070; # the cells made per mmol of glucose (gDW/mmol)
    p.Y_X_gln = 0.210; # the cells made per mmol of glutamine (gDW/mmol)
    p.Y_lac_glc = 1.23; # the lactate made per mmol of glucose (mmol/mmol)
    p.Y_amm_gln = 0.67; # the ammonia made per mmol of glutamine (mmol/mmol)

    # the feed -
    p.Glc_feed = 500.0; # the glucose concentration of the feed (mM)
    p.Gln_feed = 167.0; # the glutamine concentration of the feed (mM)

    # the feed policy -
    p.F_max = F_max; # the feed rate while the pump runs (L/h)
    p.Glc_min = Glc_min; # the pump starts below this glucose concentration (mM)
    p.Glc_max = Glc_max; # the pump stops above this glucose concentration (mM)

    # the pump starts stopped, with no switches -
    p.pump = 0.0; # stopped
    p.switch_times = Float64[]; # no switches yet
    p.switch_states = Float64[]; # no switches yet

    # return -
    return p;
end

"""
    balances!(ds, s, p::MyFedBatchParameters, t)

The material balances of the reactor, in the form `f!(ds, s, p, t)` that `ODEProblem` expects. The
pump adds feed at the rate `F = pump ⋅ F_max`, which dilutes every concentration at the rate
`D = F/V`. The cells grow at the specific rate `μ` and die at the specific rate `μ_d`:

    dV/dt   = F
    dX/dt   = (μ − μ_d − D) X
    dGlc/dt = D (Glc_feed − Glc) − (μ / Y_X_glc) X
    dGln/dt = D (Gln_feed − Gln) − (μ / Y_X_gln) X
    dP/dt   = (α_P μ + β_P) X − D P
    dLac/dt = Y_lac_glc (μ / Y_X_glc) X − D Lac
    dAmm/dt = Y_amm_gln (μ / Y_X_gln) X − D Amm

with `μ = μ_max ⋅ Glc/(K_glc + Glc) ⋅ Gln/(K_gln + Gln) ⋅ KI_lac/(KI_lac + Lac) ⋅ KI_amm/(KI_amm + Amm)`
and `μ_d = k_d ⋅ Lac/(KD_lac + Lac) ⋅ Amm/(KD_amm + Amm)`.

### Arguments
- `ds`: the time derivatives of the state, one entry per entry of `s`. The function fills it in.
- `s`: the state `[V, X, Glc, Gln, P, Lac, Amm]` at the time `t`.
- `p::MyFedBatchParameters`: the parameters, with the current state of the pump in `p.pump`.
- `t`: the time (h). The balances do not use it, but the solver passes it.

### Returns
The function returns `nothing`, and writes the derivatives into `ds`.
"""
function balances!(ds, s, p::MyFedBatchParameters, t)

    # the state; negative values of X, Glc, Gln, Lac, and Amm from round-off count as zero -
    V = s[1]; # the volume (L)
    X = max(s[2], 0.0); # the cell concentration (gDW/L)
    Glc = max(s[3], 0.0); # glucose (mM)
    Gln = max(s[4], 0.0); # glutamine (mM)
    P = s[5]; # the antibody titer (mg/L)
    Lac = max(s[6], 0.0); # lactate (mM)
    Amm = max(s[7], 0.0); # ammonia (mM)

    # the feed and the dilution it causes -
    F = p.pump * p.F_max; # the feed rate (L/h)
    D = F / V; # the dilution rate (1/h)

    # the specific rates -
    μ = p.μ_max * (Glc / (p.K_glc + Glc)) * (Gln / (p.K_gln + Gln)) *
        (p.KI_lac / (p.KI_lac + Lac)) * (p.KI_amm / (p.KI_amm + Amm)); # growth (1/h)
    μ_d = p.k_d * (Lac / (p.KD_lac + Lac)) * (Amm / (p.KD_amm + Amm)); # death (1/h)
    q_glc = μ / p.Y_X_glc; # glucose uptake (mmol/gDW/h)
    q_gln = μ / p.Y_X_gln; # glutamine uptake (mmol/gDW/h)
    q_P = p.α_P * μ + p.β_P; # antibody production (mg/gDW/h)

    # the balances -
    ds[1] = F; # volume (L/h)
    ds[2] = (μ - μ_d - D) * X; # cells (gDW/L/h)
    ds[3] = D * (p.Glc_feed - Glc) - q_glc * X; # glucose (mM/h)
    ds[4] = D * (p.Gln_feed - Gln) - q_gln * X; # glutamine (mM/h)
    ds[5] = q_P * X - D * P; # antibody (mg/L/h)
    ds[6] = p.Y_lac_glc * q_glc * X - D * Lac; # lactate (mM/h)
    ds[7] = p.Y_amm_gln * q_gln * X - D * Amm; # ammonia (mM/h)

    # return -
    return nothing;
end

# The pump switches. Each condition function is zero when glucose crosses a threshold. The solver finds
# that time, and then calls the matching switch function, which switches the pump and records the switch.

"""
    pump_start_condition(s, t, integrator) -> Float64

Glucose minus `Glc_min`. This value crosses zero from above when glucose falls below `Glc_min`,
which starts the pump. The solver checks the sign of this value at each step. When the sign changes,
the solver finds the time of the crossing and calls `start_pump!(...)`. The solver passes the state `s`,
the time `t` (h), and the integrator, whose field `integrator.p` holds the parameters.
"""
function pump_start_condition(s, t, integrator)
    return s[3] - integrator.p.Glc_min; # entry 3 of the state is glucose (mM)
end

"""
    pump_stop_condition(s, t, integrator) -> Float64

Glucose minus `Glc_max`. This value crosses zero from below when glucose rises above `Glc_max`,
which stops the pump. The solver checks the sign of this value at each step. When the sign changes,
the solver finds the time of the crossing and calls `stop_pump!(...)`. The solver passes the state `s`,
the time `t` (h), and the integrator, whose field `integrator.p` holds the parameters.
"""
function pump_stop_condition(s, t, integrator)
    return s[3] - integrator.p.Glc_max; # entry 3 of the state is glucose (mM)
end

"""
    start_pump!(integrator) -> Nothing

Start the pump, and record the time of the switch in the parameters `integrator.p`. The solver
calls this function when glucose falls below `Glc_min`. The time of the switch is `integrator.t`.
"""
function start_pump!(integrator)
    integrator.p.pump = 1.0; # the pump runs
    push!(integrator.p.switch_times, integrator.t); # the time of the switch (h)
    push!(integrator.p.switch_states, 1.0); # the pump started
    return nothing;
end

"""
    stop_pump!(integrator) -> Nothing

Stop the pump, and record the time of the switch in the parameters `integrator.p`. The solver
calls this function when glucose rises above `Glc_max`. The time of the switch is `integrator.t`.
"""
function stop_pump!(integrator)
    integrator.p.pump = 0.0; # the pump stops
    push!(integrator.p.switch_times, integrator.t); # the time of the switch (h)
    push!(integrator.p.switch_states, 0.0); # the pump stopped
    return nothing;
end

"""
    has_negative_concentration(s, p, t) -> Bool

Return `true` when a concentration in the state `s` is below `-1e-6`, more negative than round-off.
The solver then rejects the step and tries a smaller one. The arguments `p` (the parameters) and `t` (the time)
are not used, but the solver passes them.
"""
function has_negative_concentration(s, p, t)
    for i ∈ 2:length(s) # each concentration (entry 1 is the volume)
        if s[i] < -1e-6 # negative beyond round-off
            return true; # reject the step
        end
    end
    return false; # every concentration is zero or larger
end

"""
    pump_fractions(p::MyFedBatchParameters, t::Vector{Float64}) -> Vector{Float64}

The fraction of each interval `[t[k], t[k+1]]` during which the pump ran, from the switches that the
last simulation recorded in `p`. The pump is stopped at `t[1]`, unless a switch at `t[1]` starts it.

### Arguments
- `p::MyFedBatchParameters`: the parameters, with the times `p.switch_times` and the pump states
  `p.switch_states` of the switches of the last simulation, in time order.
- `t::Vector{Float64}`: the saved times of the run (h).

### Returns
A vector with `length(t) - 1` entries between `0` and `1`.
"""
function pump_fractions(p::MyFedBatchParameters, t::Vector{Float64})::Vector{Float64}

    # initialize -
    number_of_intervals = length(t) - 1; # the number of intervals of the grid
    fractions = zeros(number_of_intervals); # the fraction of each interval with the pump on

    # each interval: add up the time the pump ran -
    for k ∈ 1:number_of_intervals # each interval
        a = t[k]; # the start of the interval (h)
        b = t[k + 1]; # the end of the interval (h)
        state = 0.0; # the pump state at the start of the run
        segment_start = t[1]; # the start of the current constant stretch of the pump state
        on_time = 0.0; # the time the pump ran inside [a, b] (h)
        for j ∈ 1:length(p.switch_times) # each switch, in time order
            segment_end = p.switch_times[j]; # the current stretch ends at this switch
            if state == 1.0 # the pump ran during this stretch
                on_time = on_time + max(0.0, min(segment_end, b) - max(segment_start, a)); # its overlap with [a, b]
            end
            state = p.switch_states[j]; # the pump state after the switch
            segment_start = segment_end; # the next stretch starts at the switch
        end
        if state == 1.0 # the pump still runs after the last switch
            on_time = on_time + max(0.0, b - max(segment_start, a)); # its overlap with [a, b]
        end
        fractions[k] = on_time / (b - a); # the fraction of the interval
    end

    # return -
    return fractions;
end

"""
    simulate(p::MyFedBatchParameters; s₀::Vector{Float64}, t_final::Float64, Δt_save::Float64) -> NamedTuple

Simulate one run of the reactor from `s₀` at time zero to `t_final`, with the pump switched by the
feed policy in `p`. The state is saved every `Δt_save` hours. The method that takes a feed
schedule follows a prescribed feed rate instead of the feed policy.

### Arguments
- `p::MyFedBatchParameters`: the parameters and the feed policy, from the `build_parameters(...)` function.
  The simulation resets the pump to stopped and records the switches in `p`.
- `s₀::Vector{Float64}`: the state at time zero, `[V, X, Glc, Gln, P, Lac, Amm]`.
- `t_final::Float64`: the end of the run (h).
- `Δt_save::Float64`: the time between saved states (h); `t_final/Δt_save` must be a whole number.

### Returns
The named tuple `(t = t, s = s, pump = pump, feed = feed)`:
- `t::Vector{Float64}`: the saved times `0, Δt_save, …, t_final` (h).
- `s::Matrix{Float64}`: the saved states, one row per saved time and one column per entry of the state.
- `pump::Vector{Float64}`: the fraction of each interval `[t[k], t[k+1]]` during which the pump ran,
  with `length(t) - 1` entries.
- `feed::Vector{Float64}`: the mean feed rate of each interval (L/h), the pump fraction times `F_max`,
  with `length(t) - 1` entries.

### Errors
Throws an `ArgumentError` if `t_final/Δt_save` is not a whole number of at least `1`. Throws an
error if the solver stops before `t_final`.

### Example
```julia
run = FedBatchBioreactor.simulate(p; s₀ = [10.0, 0.3, 25.0, 8.0, 0.0, 0.0, 0.0], t_final = 336.0, Δt_save = 1.0);
```
"""
function simulate(p::MyFedBatchParameters; s₀::Vector{Float64}, t_final::Float64, Δt_save::Float64)::NamedTuple

    # initialize -
    number_of_saves = round(Int, t_final / Δt_save); # the number of save steps
    if number_of_saves < 1 || abs(number_of_saves * Δt_save - t_final) > 1e-9 * t_final # the save step must divide the run
        throw(ArgumentError("t_final/Δt_save must be a whole number of at least 1"));
    end
    t = zeros(number_of_saves + 1); # the save times, filled below
    for k ∈ 0:number_of_saves # each save time
        t[k + 1] = k * Δt_save; # built from the index, so rounding errors do not add up
    end
    t[end] = t_final; # the last save time is the end of the run

    # reset the pump: stopped, with no switches -
    p.pump = 0.0; # stopped
    p.switch_times = Float64[]; # no switches yet
    p.switch_states = Float64[]; # no switches yet

    # glucose that starts below Glc_min never falls through it, so the pump starts at time zero -
    if s₀[3] < p.Glc_min
        p.pump = 1.0; # the pump runs
        push!(p.switch_times, 0.0); # the time of the switch (h)
        push!(p.switch_states, 1.0); # the pump started
    end

    # the problem and the two pump switches -
    problem = OrdinaryDiffEqTsit5.ODEProblem(balances!, copy(s₀), (0.0, t_final), p); # the balances, the starting state, the span, and the parameters
    # ContinuousCallback(condition, rising, falling) calls rising when the condition rises through zero,
    # and falling when it falls through zero; nothing means "do nothing" in that direction -
    start = OrdinaryDiffEqTsit5.ContinuousCallback(pump_start_condition, nothing, start_pump!); # glucose falls below Glc_min: start the pump
    stop = OrdinaryDiffEqTsit5.ContinuousCallback(pump_stop_condition, stop_pump!, nothing); # glucose rises above Glc_max: stop the pump
    switches = OrdinaryDiffEqTsit5.CallbackSet(start, stop); # both switches

    # solve with the Tsit5 method -
    solution = OrdinaryDiffEqTsit5.solve(problem, OrdinaryDiffEqTsit5.Tsit5(); # the library solver
        callback = switches, # switch the pump when glucose crosses a threshold
        saveat = t, # save the state at the save times
        reltol = 1e-6, # the error allowed in each step, relative to each entry of the state
        abstol = 1e-8, # the error allowed near zero
        isoutofdomain = has_negative_concentration); # retry a step that makes a concentration negative
    if solution.retcode != OrdinaryDiffEqTsit5.ReturnCode.Success # the solver stopped early
        error("the reactor simulation stopped before t_final");
    end

    # the saved states, one row per saved time -
    s = zeros(length(t), length(s₀)); # filled below
    for k ∈ 1:length(t) # each saved time
        state = solution(t[k]); # the state at t[k]: calling the solution at a time returns the state at that time
        for i ∈ 1:length(s₀) # each entry of the state
            s[k, i] = state[i]; # entry i of the state at t[k]
        end
    end

    # the fraction of each interval during which the pump ran, and the mean feed rate of each interval -
    pump = pump_fractions(p, t); # one entry per interval [t[k], t[k+1]]
    feed = zeros(length(pump)); # the mean feed rate of each interval (L/h), filled below
    for k ∈ 1:length(pump) # each interval
        feed[k] = pump[k] * p.F_max; # the pump ran at F_max for this fraction of the interval
    end

    # return -
    return (t = t, s = s, pump = pump, feed = feed);
end

"""
    simulate(p::MyFedBatchParameters, feed_schedule::Vector{Float64}; s₀::Vector{Float64}, t_final::Float64, Δt_save::Float64) -> NamedTuple

Simulate one run of the reactor that follows a prescribed feed schedule instead of the feed
policy. The feed rate is `feed_schedule[k]` (L/h) for the whole interval `[t[k], t[k+1]]`, and the
three numbers of the feed policy in `p` are not used. The simulation works on a copy of `p`, so
the parameters that the caller passes do not change.

### Arguments
- `p::MyFedBatchParameters`: the parameters, from the `build_parameters(...)` function. Only the
  kinetic constants, the yields, and the feed concentrations are used.
- `feed_schedule::Vector{Float64}`: the feed rate of each interval (L/h), one entry per interval,
  each zero or larger.
- `s₀::Vector{Float64}`: the state at time zero, `[V, X, Glc, Gln, P, Lac, Amm]`.
- `t_final::Float64`: the end of the run (h).
- `Δt_save::Float64`: the time between saved states (h), which is also the length of each interval
  of the schedule; `t_final/Δt_save` must be a whole number.

### Returns
The named tuple `(t = t, s = s, pump = pump, feed = feed)`:
- `t::Vector{Float64}`: the saved times `0, Δt_save, …, t_final` (h).
- `s::Matrix{Float64}`: the saved states, one row per saved time and one column per entry of the state.
- `pump::Vector{Float64}`: `1.0` for an interval with a feed rate above zero, and `0.0` otherwise.
- `feed::Vector{Float64}`: the feed rate of each interval (L/h), a copy of `feed_schedule`.

### Errors
Throws an `ArgumentError` if `t_final/Δt_save` is not a whole number of at least `1`, if the
schedule does not have one entry per interval, or if a feed rate is negative, `NaN`, or infinite.
Throws an error if the solver stops before the end of an interval.

### Example
```julia
p = FedBatchBioreactor.build_parameters(F_max = 0.2, Glc_min = 3.0, Glc_max = 20.0);
run = FedBatchBioreactor.simulate(p, fill(0.05, 336); s₀ = [10.0, 0.3, 25.0, 8.0, 0.0, 0.0, 0.0], t_final = 336.0, Δt_save = 1.0);
```
"""
function simulate(p::MyFedBatchParameters, feed_schedule::Vector{Float64}; s₀::Vector{Float64},
    t_final::Float64, Δt_save::Float64)::NamedTuple

    # initialize -
    number_of_saves = round(Int, t_final / Δt_save); # the number of intervals
    if number_of_saves < 1 || abs(number_of_saves * Δt_save - t_final) > 1e-9 * t_final # the save step must divide the run
        throw(ArgumentError("t_final/Δt_save must be a whole number of at least 1"));
    end
    if length(feed_schedule) != number_of_saves # one feed rate per interval
        throw(ArgumentError("the feed schedule needs one feed rate per interval: $(number_of_saves) entries, not $(length(feed_schedule))"));
    end
    for k ∈ 1:number_of_saves # each interval
        if !(isfinite(feed_schedule[k]) && feed_schedule[k] >= 0.0) # a pump cannot remove culture, and NaN or Inf is not a rate
            throw(ArgumentError("every feed rate of the schedule must be a finite number, zero or larger, but entry $(k) is $(feed_schedule[k])"));
        end
    end
    t = zeros(number_of_saves + 1); # the save times, filled below
    for k ∈ 0:number_of_saves # each save time
        t[k + 1] = k * Δt_save; # built from the index, so rounding errors do not add up
    end
    t[end] = t_final; # the last save time is the end of the run

    # a copy of the parameters: the pump always runs, at the feed rate of the current interval -
    q = deepcopy(p); # the caller's parameters stay as they are
    q.pump = 1.0; # the balances use the feed rate pump ⋅ F_max, so F_max holds the feed rate
    q.switch_times = Float64[]; # the schedule has no pump switches
    q.switch_states = Float64[]; # the schedule has no pump switches

    # integrate one interval at a time, each from the state at the end of the one before -
    s = zeros(length(t), length(s₀)); # the saved states, one row per saved time
    for i ∈ 1:length(s₀) # each entry of the state
        s[1, i] = s₀[i]; # the state at time zero
    end
    state = copy(s₀); # the state at the start of the current interval
    for k ∈ 1:number_of_saves # each interval
        q.F_max = feed_schedule[k]; # the feed rate of interval k (L/h)
        problem = OrdinaryDiffEqTsit5.ODEProblem(balances!, state, (t[k], t[k + 1]), q); # the balances over interval k
        solution = OrdinaryDiffEqTsit5.solve(problem, OrdinaryDiffEqTsit5.Tsit5(); # the library solver
            save_everystep = false, # keep only the end of the interval
            reltol = 1e-6, # the error allowed in each step, relative to each entry of the state
            abstol = 1e-8, # the error allowed near zero
            isoutofdomain = has_negative_concentration); # retry a step that makes a concentration negative
        if solution.retcode != OrdinaryDiffEqTsit5.ReturnCode.Success # the solver stopped early
            error("the reactor simulation stopped before the end of interval $(k)");
        end
        state = copy(solution.u[end]); # the state at the end of interval k
        for i ∈ 1:length(s₀) # each entry of the state
            s[k + 1, i] = state[i]; # the state at t[k+1]
        end
    end

    # the pump record and the feed record -
    pump = zeros(number_of_saves); # 1.0 for an interval with feed, filled below
    for k ∈ 1:number_of_saves # each interval
        if feed_schedule[k] > 0.0 # the pump ran during interval k
            pump[k] = 1.0;
        end
    end
    feed = copy(feed_schedule); # the feed rate of each interval (L/h)

    # return -
    return (t = t, s = s, pump = pump, feed = feed);
end

"""
    sample_policies(rng::AbstractRNG, number_of_runs::Int) -> Matrix{Float64}

Draw a feed policy for each run, uniformly within the ranges of the CHEME 5800 L15d lab: `F_max`
between `0.01` and `0.5` L/h, `Glc_min` between `1` and `5` mM, and `Glc_max` between `10` and
`30` mM. The draws go run by run, and within each run in the order `F_max`, `Glc_min`, `Glc_max`,
so that a seeded generator gives the CHEME 5800 policies.

### Arguments
- `rng::AbstractRNG`: the random number generator, for example `Xoshiro(5800)`.
- `number_of_runs::Int`: the number of runs, at least `1`.

### Returns
A matrix with one row per run and the columns `F_max`, `Glc_min`, and `Glc_max`.

### Example
```julia
policies = FedBatchBioreactor.sample_policies(Xoshiro(5800), 50); # 50 runs × 3 numbers
```
"""
function sample_policies(rng::AbstractRNG, number_of_runs::Int)::Matrix{Float64}

    # check -
    if number_of_runs < 1 # at least one run
        throw(ArgumentError("number_of_runs must be at least 1"));
    end

    # the range of each number of the policy: F_max (L/h), Glc_min (mM), Glc_max (mM) -
    lower = [0.01, 1.0, 10.0]; # the lower end of each range
    upper = [0.5, 5.0, 30.0]; # the upper end of each range

    # draw run by run, and within a run in the column order -
    policies = zeros(number_of_runs, 3); # filled below
    for i ∈ 1:number_of_runs # each run
        for j ∈ 1:3 # each number of the policy
            policies[i, j] = lower[j] + (upper[j] - lower[j]) * rand(rng); # uniform within the range
        end
    end

    # return -
    return policies;
end

"""
    add_assay_noise(s::Matrix{Float64}, rng::AbstractRNG; cv::Float64 = 0.05) -> Matrix{Float64}

Corrupt the states of a run with relative noise, to play the part of the assays. Entry `(k, j)`
becomes `s[k, j] ⋅ (1 + cv ⋅ z)`, where `z` is a standard normal draw. The draws go row by row,
and within each row column by column, as in the CHEME 5800 L15d lab.

### Arguments
- `s::Matrix{Float64}`: the states of a run, one row per saved time and one column per entry of the state.
- `rng::AbstractRNG`: the random number generator, for example `Xoshiro(5801)`.
- `cv::Float64`: the relative size of the noise, the coefficient of variation; `0.05` is 5%.

### Returns
The noisy states, the same size as `s`. A state that is exactly zero stays zero.

### Example
```julia
measured = FedBatchBioreactor.add_assay_noise(run.s, Xoshiro(5801)); # 5% relative noise
```
"""
function add_assay_noise(s::Matrix{Float64}, rng::AbstractRNG; cv::Float64 = 0.05)::Matrix{Float64}

    # initialize -
    (number_of_rows, number_of_columns) = size(s); # the size of s
    noisy = zeros(number_of_rows, number_of_columns); # the noisy states, filled below

    # each entry, row by row: multiply by one plus a relative error -
    for k ∈ 1:number_of_rows # each saved time
        for j ∈ 1:number_of_columns # each entry of the state
            noisy[k, j] = s[k, j] * (1.0 + cv * randn(rng)); # a relative error of size cv
        end
    end

    # return -
    return noisy;
end

"""
    scale_columns(M::AbstractMatrix{<:Real}, lower::Vector{Float64}, upper::Vector{Float64}) -> Matrix{Float64}

Scale each column of `M` so that `lower[j]` maps to `0` and `upper[j]` maps to `1`. Entry `(k, j)`
becomes `(M[k, j] − lower[j]) / (upper[j] − lower[j])`. A column whose two bounds are equal becomes
zero. In a column with `upper[j] > lower[j]`, a value below `lower[j]` scales below `0`, and a value
above `upper[j]` scales above `1`.

### Arguments
- `M::AbstractMatrix{<:Real}`: the values to scale, one column per entry: the measurements of a run, one row per saved time, or a feed policy as a matrix with one row.
- `lower::Vector{Float64}`: the lower bound of each column, one entry per column of `M`.
- `upper::Vector{Float64}`: the upper bound of each column, one entry per column of `M`.

### Returns
The scaled matrix, the same size as `M`.

### Example
```julia
s_scaled = FedBatchBioreactor.scale_columns(measured, lower, upper); # the scaled measurements of a run
```
"""
function scale_columns(M::AbstractMatrix{<:Real}, lower::Vector{Float64}, upper::Vector{Float64})::Matrix{Float64}

    # initialize -
    (number_of_rows, number_of_columns) = size(M); # the size of M
    scaled = zeros(number_of_rows, number_of_columns); # the scaled matrix, filled below

    # each column: subtract its lower bound, and divide by its range -
    for j ∈ 1:number_of_columns # each column
        width = upper[j] - lower[j]; # the range of column j
        if width > 0.0 # a column with a range; a column without one stays zero
            for k ∈ 1:number_of_rows # each row
                scaled[k, j] = (M[k, j] - lower[j]) / width; # entry (k, j) as a fraction of the range of column j
            end
        end
    end

    # return -
    return scaled;
end

"""
    unscale_columns(M::AbstractMatrix{<:Real}, lower::Vector{Float64}, upper::Vector{Float64}) -> Matrix{Float64}

Undo the scaling of the `scale_columns(...)` function, and convert each column of `M` back to its
units. Entry `(k, j)` becomes `lower[j] + M[k, j] ⋅ (upper[j] − lower[j])`.

### Arguments
- `M::AbstractMatrix{<:Real}`: the scaled values, one row per saved time and one column per entry.
- `lower::Vector{Float64}`: the lower bound of each column, the same bounds that scaled the values.
- `upper::Vector{Float64}`: the upper bound of each column, the same bounds that scaled the values.

### Returns
The matrix in its units, the same size as `M`.

### Example
```julia
forecast = FedBatchBioreactor.unscale_columns(ŝ, lower, upper); # the forecasts of a run in their units
```
"""
function unscale_columns(M::AbstractMatrix{<:Real}, lower::Vector{Float64}, upper::Vector{Float64})::Matrix{Float64}

    # initialize -
    (number_of_rows, number_of_columns) = size(M); # the size of M
    unscaled = zeros(number_of_rows, number_of_columns); # the matrix in its own units, filled below

    # each column: multiply by its range, and add its lower bound -
    for j ∈ 1:number_of_columns # each column
        for k ∈ 1:number_of_rows # each row
            unscaled[k, j] = lower[j] + M[k, j] * (upper[j] - lower[j]); # entry (k, j) in its units
        end
    end

    # return -
    return unscaled;
end

end # module

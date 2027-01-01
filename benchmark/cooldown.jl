# Thermal cooldown shared by the benchmark harnesses (compare/compare.jl and
# bench_dense_factorizations.jl).
#
# Thin laptops throttle within seconds of sustained AVX load, so a library
# measured right after another one runs on a hotter, slower chip. The
# harnesses therefore interleave libraries per case and, with `--cool`, wait
# before every measurement until the CPU package temperature is back near
# its idle level:
#
#   --cool=auto   threshold = min(package temperature at harness start + 5, 60)°C;
#                 no cooldown if the OS exposes no package sensor (reported in
#                 the output)
#   --cool=<C>    wait until the package is at or below C degrees Celsius
#                 (an error if there is no sensor)
#   --cool=off    no cooldown
#
# A wait gives up after `COOL_MAX_WAIT_S` seconds with a warning (e.g. a
# machine that idles above the threshold); with `auto` the threshold is then
# raised to the temperature reached, so later waits do not time out again.

const COOL_MAX_WAIT_S = 180.0

# Linux package-temperature sensor: the `x86_pkg_temp` thermal zone (Intel),
# else a k10temp (AMD Tctl) / coretemp hwmon input. `nothing` elsewhere.
function package_temp_sensor()
    Sys.islinux() || return nothing
    tz = "/sys/class/thermal"
    if isdir(tz)
        for z in readdir(tz)
            startswith(z, "thermal_zone") || continue
            t = joinpath(tz, z, "type")
            isfile(t) && strip(read(t, String)) == "x86_pkg_temp" || continue
            return joinpath(tz, z, "temp")
        end
    end
    hw = "/sys/class/hwmon"
    if isdir(hw)
        for h in readdir(hw)
            nf = joinpath(hw, h, "name")
            isfile(nf) && strip(read(nf, String)) in ("k10temp", "coretemp") || continue
            p = joinpath(hw, h, "temp1_input")
            isfile(p) && return p
        end
    end
    return nothing
end

read_temp_c(path) = parse(Int, strip(read(path, String))) / 1000

mutable struct CoolConfig
    sensor::Union{Nothing,String}
    threshold::Float64
    adaptive::Bool
    description::String
end

# Parses a `--cool=` value; `sensor === nothing` disables the cooldown.
function cool_config(spec::AbstractString)
    spec == "off" && return CoolConfig(nothing, NaN, false, "off")
    sensor = package_temp_sensor()
    if spec == "auto"
        sensor === nothing &&
            return CoolConfig(nothing, NaN, false, "off (no package temperature sensor)")
        thr = min(read_temp_c(sensor) + 5, 60.0)
        return CoolConfig(sensor, thr, true, "auto (package <= $(round(thr; digits=1))°C)")
    end
    thr = tryparse(Float64, spec)
    thr === nothing &&
        error("--cool must be auto, off or a temperature in °C; got $(repr(spec))")
    sensor === nothing && error("--cool=$spec: no CPU package temperature sensor found")
    return CoolConfig(sensor, thr, false, "package <= $(thr)°C")
end

function cooldown(cfg::CoolConfig)
    cfg.sensor === nothing && return nothing
    t0 = time()
    while (t = read_temp_c(cfg.sensor)) > cfg.threshold
        if time() - t0 > COOL_MAX_WAIT_S
            msg = "cooldown: package still at $(t)°C (> $(cfg.threshold)°C) after $(COOL_MAX_WAIT_S) s"
            if cfg.adaptive
                cfg.threshold = t + 2
                @warn "$msg; raising the threshold to $(cfg.threshold)°C"
            else
                @warn "$msg; continuing"
            end
            return nothing
        end
        sleep(0.5)
    end
    return nothing
end

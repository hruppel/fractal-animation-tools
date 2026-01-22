#!/usr/bin/env julia

using Colors
using ColorSchemes
using FileIO
using Images
using ProgressMeter
using Dates
using Printf
using Statistics
using SpecialFunctions

function parse_config(config_file::String)
    params = Dict{String, Any}()
    for line in eachline(config_file)
        stripped = strip(line)
        if isempty(stripped) || startswith(stripped, "#")
            continue
        end
        if occursin("=", stripped)
            parts = split(stripped, "=", limit=2)
            if length(parts) == 2
                key = strip(parts[1])
                value = strip(parts[2])
                try
                    params[key] = parse(Float64, value)
                catch
                    try
                        params[key] = parse(Int, value)
                    catch
                        params[key] = value
                    end
                end
            end
        end
    end
    return params
end

function parse_route(route_file::String)
    waypoints = Tuple{Float64, Float64}[]
    for line in eachline(route_file)
        stripped = strip(line)
        if isempty(stripped) || startswith(stripped, "#")
            continue
        end
        parts = split(stripped, ",")
        if length(parts) >= 2
            real_val = parse(Float64, strip(parts[1]))
            imag_val = parse(Float64, strip(parts[2]))
            push!(waypoints, (real_val, imag_val))
        end
    end
    return waypoints
end

function orange_dragon_function(z::Complex{Float64}, constant::Complex{Float64},
                                c1::Complex{Float64}, c2::Complex{Float64}, c3::Complex{Float64})
    z2 = z * z
    z4 = z2 * z2
    erf_term = c3 * erf(abs(real(sin(z))))
    delta_z = constant + c2 * z2 + erf_term + c1 * z4
    return z - delta_z
end

function orange_dragon_derivative(z::Complex{Float64}, constant::Complex{Float64},
                                 c1::Complex{Float64}, c2::Complex{Float64}, c3::Complex{Float64})
    h = 1e-8
    f_z = orange_dragon_function(z, constant, c1, c2, c3)
    f_z_plus = orange_dragon_function(z + h, constant, c1, c2, c3)
    return (f_z_plus - f_z) / h
end

function calculate_lyapunov(width::Int, height::Int, constant::Complex{Float64},
                           c1::Complex{Float64}, c2::Complex{Float64}, c3::Complex{Float64},
                           x_min::Float64, x_max::Float64, y_min::Float64, y_max::Float64;
                           max_iter::Int=100, skip_iter::Int=10)
    lyap_map = zeros(Float64, height, width)
    for j in 1:width
        Threads.@threads for i in 1:height
            x = x_min + (i - 1) * (x_max - x_min) / (height - 1)
            y = y_min + (j - 1) * (y_max - y_min) / (width - 1)
            z = Complex(x, y)
            lyap_sum = 0.0
            escaped = false
            for iter in 1:skip_iter
                if abs(z) > 1e6
                    escaped = true
                    break
                end
                z = orange_dragon_function(z, constant, c1, c2, c3)
            end
            if !escaped
                valid_count = 0
                for iter in 1:max_iter
                    if abs(z) > 1e6
                        break
                    end
                    deriv = orange_dragon_derivative(z, constant, c1, c2, c3)
                    deriv_mag = abs(deriv)
                    if deriv_mag > 1e-12 && deriv_mag < 1e12
                        lyap_sum += log(deriv_mag)
                        valid_count += 1
                    end
                    z = orange_dragon_function(z, constant, c1, c2, c3)
                end
                if valid_count > 0
                    lyap_map[i, j] = lyap_sum / valid_count
                end
            end
        end
    end
    return lyap_map
end

function adaptive_histogram_stretch(lyap_map::Matrix{Float64}, gamma::Float64=0.7;
                                   colorscheme_name::String="inferno")
    positive_vals = filter(x -> x > 0 && isfinite(x), lyap_map[:])
    if isempty(positive_vals)
        return zeros(RGB{Float32}, size(lyap_map))
    end
    p2 = quantile(positive_vals, 0.02)
    p98 = quantile(positive_vals, 0.98)
    if p98 <= p2
        p98 = p2 + 1.0
    end
    height, width = size(lyap_map)
    img = zeros(RGB{Float32}, height, width)
    scheme = getfield(ColorSchemes, Symbol(colorscheme_name))
    for i in 1:height, j in 1:width
        if lyap_map[i, j] > 0 && isfinite(lyap_map[i, j])
            norm_val = clamp((lyap_map[i, j] - p2) / (p98 - p2), 0, 1)
            norm_val = norm_val^gamma
            norm_val = 3*norm_val^2 - 2*norm_val^3
            color = get(scheme, norm_val)
            img[i, j] = RGB{Float32}(color.r, color.g, color.b)
        else
            img[i, j] = RGB{Float32}(0, 0, 0)
        end
    end
    return img
end

function interpolate_waypoints(waypoints::Vector{Tuple{Float64, Float64}}, frames_per_segment::Int)
    if length(waypoints) < 2
        error("Need at least 2 waypoints")
    end
    all_frames = Tuple{Float64, Float64}[]
    for i in 1:(length(waypoints) - 1)
        start_real, start_imag = waypoints[i]
        end_real, end_imag = waypoints[i + 1]
        for f in 0:(frames_per_segment - 1)
            t = f / frames_per_segment
            real_val = start_real + t * (end_real - start_real)
            imag_val = start_imag + t * (end_imag - start_imag)
            push!(all_frames, (real_val, imag_val))
        end
    end
    push!(all_frames, waypoints[end])
    return all_frames
end

function main()
    if length(ARGS) < 2
        println("Usage: julia render_route.jl config.conf route.txt [--frames-per-segment 150]")
        exit(1)
    end
    config_file = ARGS[1]
    route_file = ARGS[2]
    frames_per_segment = 150
    for i in 1:length(ARGS)-1
        if ARGS[i] == "--frames-per-segment"
            frames_per_segment = parse(Int, ARGS[i+1])
        end
    end
    params = parse_config(config_file)
    width = Int(get(params, "width", 800))
    height = Int(get(params, "height", 800))
    const_real = get(params, "const_real", -0.16)
    const_imag = get(params, "const_imag", 0.0)
    constant = Complex(const_real, const_imag)
    c1_real = get(params, "c1_real", 0.1)
    c1_imag = get(params, "c1_imag", -0.05)
    c1 = Complex(c1_real, c1_imag)
    c2_real = get(params, "c2_real", -0.1)
    c2_imag = get(params, "c2_imag", -0.25)
    c2 = Complex(c2_real, c2_imag)
    c3_real = get(params, "c3_real", 0.33)
    c3_imag = get(params, "c3_imag", 0.055)
    cx = get(params, "cx", -1.8)
    cy = get(params, "cy", -2.2)
    zoom = get(params, "zoom", 0.8)
    max_iter = Int(get(params, "max_iterations", 500))
    skip_iter = Int(get(params, "skip_iterations", 20))
    colorscheme_name = string(get(params, "color_scheme", "inferno"))
    rw = 4.0 / (width * zoom)
    rcxw = cx + 2.0 * (1.0 - 1.0/zoom)
    rcyw = cy + 2.0 * (1.0 - 1.0/zoom)
    x_min = rcxw + rw
    x_max = rcxw + height * rw
    y_min = rcyw + rw
    y_max = rcyw + width * rw
    waypoints = parse_route(route_file)
    println("Loaded $(length(waypoints)) waypoints")
    all_frames = interpolate_waypoints(waypoints, frames_per_segment)
    total_frames = length(all_frames)
    println("Rendering $total_frames frames")
    timestamp = Dates.format(now(), "yyyymmdd_HHMMSS")
    output_dir = "route_render_$(timestamp)"
    mkpath(output_dir)
    mkpath(joinpath(output_dir, "frames"))
    @showprogress "Rendering..." for (frame_num, (c3_r, c3_i)) in enumerate(all_frames)
        c3 = Complex(c3_r, c3_i)
        lyap_map = calculate_lyapunov(width, height, constant, c1, c2, c3,
                                     x_min, x_max, y_min, y_max,
                                     max_iter=max_iter, skip_iter=skip_iter)
        img = adaptive_histogram_stretch(lyap_map, 0.7, colorscheme_name=colorscheme_name)
        frame_path = joinpath(output_dir, "frames", @sprintf("frame_%05d.png", frame_num))
        save(frame_path, img)
    end
    println("Done! Output in $output_dir")
    println("To make video: ffmpeg -framerate 30 -i $output_dir/frames/frame_%05d.png -c:v libx264 -pix_fmt yuv420p animation.mp4")
end

main()


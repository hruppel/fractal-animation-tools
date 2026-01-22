#!/usr/bin/env julia

"""
Lyapunov Square Grid High Contrast Explorer
============================================

Generates an N×N grid of fractal images by varying parameters over specified bounds.
Computes interest scores for each point and creates visualizations.

USAGE (Single Complex Parameter - varies real and imag of one coefficient):
    julia lyapunov_square_high_contrast.jl config.conf method param real_min real_max imag_min imag_max N [--stamp]

    param: c1, c2, c3, const

USAGE (Dual Parameter Mode - varies two independent parameters):
    julia lyapunov_square_high_contrast.jl config.conf method param1 min1 max1 param2 min2 max2 N [--stamp]

    param1, param2: const_real, const_imag, c1_real, c1_imag, c2_real, c2_imag, c3_real, c3_imag

EXAMPLES:
    # Single complex parameter (c1_real on rows, c1_imag on columns)
    julia lyapunov_square_high_contrast.jl config.conf 1 c1 0.0 0.2 -0.15 0.05 12 --stamp

    # Dual parameter mode (const_real on rows, c2_imag on columns)
    julia lyapunov_square_high_contrast.jl config.conf 1 const_real -0.25 -0.05 c2_imag -0.3 -0.1 12 --stamp

OUTPUT:
    Creates: lyapunov_square_{param}_{N}x{N}_{timestamp}/
      - frames/frame_NNNNN.png : Individual fractal images
      - parameters.csv         : Parameter values and interest scores
      - interest_map.png       : Colored grid visualization
      - hotspots.csv           : Top 50 interesting points ranked
      - grid_summary.txt       : Configuration summary
"""

using Colors
using ColorSchemes
using FileIO
using Images
using ProgressMeter
using Dates
using Printf
using Statistics
using SpecialFunctions
using DelimitedFiles

# ============================================================================
# CONFIGURATION PARSING
# ============================================================================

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

# ============================================================================
# ORANGE DRAGON FUNCTION
# ============================================================================

function orange_dragon_function(z::Complex{Float64}, constant::Complex{Float64},
                                c1::Complex{Float64}, c2::Complex{Float64}, c3::Complex{Float64})
    z2 = z * z
    z4 = z2 * z2
    # c3 term with erf creates internal structure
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

# ============================================================================
# LYAPUNOV CALCULATION
# ============================================================================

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

# ============================================================================
# COLORING METHODS
# ============================================================================

function adaptive_histogram_stretch(lyap_map::Matrix{Float64}, gamma::Float64=0.7;
                                   colorscheme_name::String="leonardo")
    positive_vals = filter(x -> x > 0, lyap_map[:])

    if isempty(positive_vals)
        return zeros(RGB{Float32}, size(lyap_map))
    end

    p2 = quantile(positive_vals, 0.02)
    p98 = quantile(positive_vals, 0.98)

    height, width = size(lyap_map)
    img = zeros(RGB{Float32}, height, width)

    scheme = getfield(ColorSchemes, Symbol(colorscheme_name))

    for i in 1:height, j in 1:width
        if lyap_map[i, j] > 0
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

# ============================================================================
# INTEREST METRIC CALCULATION
# ============================================================================

function laplacian_variance(img::Matrix{<:Colorant})
    gray_img = Gray.(img)
    h, w = size(gray_img)
    laplacian = zeros(Float64, h, w)

    for i in 2:h-1
        for j in 2:w-1
            laplacian[i,j] = Float64(gray(gray_img[i+1,j])) + Float64(gray(gray_img[i-1,j])) +
                            Float64(gray(gray_img[i,j+1])) + Float64(gray(gray_img[i,j-1])) -
                            4.0 * Float64(gray(gray_img[i,j]))
        end
    end

    return var(laplacian)
end

function gradient_magnitude(img::Matrix{<:Colorant})
    gray_img = Gray.(img)
    h, w = size(gray_img)
    grad_sum = 0.0

    for i in 2:h-1
        for j in 2:w-1
            dx = Float64(gray(gray_img[i,j+1])) - Float64(gray(gray_img[i,j-1]))
            dy = Float64(gray(gray_img[i+1,j])) - Float64(gray(gray_img[i-1,j]))
            grad_sum += sqrt(dx^2 + dy^2)
        end
    end

    return grad_sum / ((h-2) * (w-2))
end

function image_entropy(img::Matrix{<:Colorant})
    gray_img = Gray.(img)
    hist = zeros(256)
    for pixel in gray_img
        bin = clamp(Int(floor(Float64(gray(pixel)) * 255)) + 1, 1, 256)
        hist[bin] += 1
    end

    total = sum(hist)
    probs = hist ./ total

    entropy = 0.0
    for p in probs
        if p > 0
            entropy -= p * log2(p)
        end
    end

    return entropy
end

"""
Spatial coherence - rewards bright pixels that have bright neighbors.
Scattered dots score low, coherent bright regions score high.
"""
function spatial_coherence(img::Matrix{<:Colorant}, threshold::Float64=0.1)
    gray_img = Gray.(img)
    h, w = size(gray_img)

    coherence_sum = 0.0
    bright_count = 0

    for i in 2:h-1
        for j in 2:w-1
            val = Float64(gray(gray_img[i, j]))
            if val > threshold
                bright_count += 1
                # Count how many of the 8 neighbors are also bright
                neighbors_bright = 0
                for di in -1:1
                    for dj in -1:1
                        if di == 0 && dj == 0
                            continue
                        end
                        neighbor_val = Float64(gray(gray_img[i+di, j+dj]))
                        if neighbor_val > threshold
                            neighbors_bright += 1
                        end
                    end
                end
                # Score: bright pixel with bright neighbors = coherent
                coherence_sum += neighbors_bright / 8.0
            end
        end
    end

    if bright_count == 0
        return 0.0
    end

    # Average coherence per bright pixel, scaled by fraction of image that's bright
    avg_coherence = coherence_sum / bright_count
    bright_fraction = bright_count / ((h-2) * (w-2))

    # Reward both coherence AND having substantial bright area
    return avg_coherence * sqrt(bright_fraction) * 1000
end

"""
Coherent mass - erode bright regions by requiring neighbors to also be bright.
Measures what remains after erosion. Scattered dots disappear, coherent regions survive.
"""
function coherent_bright_mass(img::Matrix{<:Colorant}, threshold::Float64=0.1, min_neighbors::Int=4)
    gray_img = Gray.(img)
    h, w = size(gray_img)

    surviving_mass = 0.0
    total_bright = 0.0

    for i in 2:h-1
        for j in 2:w-1
            val = Float64(gray(gray_img[i, j]))
            if val > threshold
                total_bright += val

                # Count bright neighbors
                neighbors_bright = 0
                for di in -1:1
                    for dj in -1:1
                        if di == 0 && dj == 0
                            continue
                        end
                        if Float64(gray(gray_img[i+di, j+dj])) > threshold
                            neighbors_bright += 1
                        end
                    end
                end

                # Only count this pixel if it has enough bright neighbors (erosion)
                if neighbors_bright >= min_neighbors
                    surviving_mass += val
                end
            end
        end
    end

    if total_bright == 0
        return 0.0
    end

    # Ratio of coherent mass to total bright mass
    return (surviving_mass / total_bright) * 100
end

"""
Local brightness variance in windows - high when there are coherent structures
with varying intensity, low for uniform or scattered images.
"""
function local_structure_score(img::Matrix{<:Colorant}, window_size::Int=16)
    gray_img = Gray.(img)
    h, w = size(gray_img)

    structure_sum = 0.0
    window_count = 0

    for i in 1:window_size:(h - window_size)
        for j in 1:window_size:(w - window_size)
            # Get window
            window_vals = Float64[]
            for di in 0:window_size-1
                for dj in 0:window_size-1
                    push!(window_vals, Float64(gray(gray_img[i+di, j+dj])))
                end
            end

            # Window with high mean AND high variance = interesting structure
            window_mean = mean(window_vals)
            window_var = var(window_vals)

            # Score windows that have both brightness and variation
            if window_mean > 0.05
                structure_sum += window_mean * sqrt(window_var)
            end
            window_count += 1
        end
    end

    if window_count == 0
        return 0.0
    end

    return (structure_sum / window_count) * 1000
end

function calculate_interest_score(img::Matrix{<:Colorant})
    # Original metrics
    lap_var = laplacian_variance(img)
    grad_mag = gradient_magnitude(img)
    entropy = image_entropy(img)

    # New coherence metrics
    coherence = spatial_coherence(img, 0.1)
    coherent_mass = coherent_bright_mass(img, 0.1, 4)
    local_structure = local_structure_score(img, 16)

    # Combined score emphasizing coherent structures
    # Original: lap_var * 1e6 + grad_mag * 100 + entropy * 10
    # New: weight coherence metrics more heavily
    score = lap_var * 1e5 +           # Reduced weight on raw Laplacian
            grad_mag * 50 +            # Reduced weight on scattered gradients
            entropy * 10 +             # Keep entropy
            coherence * 500 +          # Reward clustered bright regions
            coherent_mass * 200 +      # Reward regions that survive erosion
            local_structure * 300      # Reward structured local patterns

    return score
end

# ============================================================================
# STAMPING
# ============================================================================

function draw_digit(img, digit, base_x, base_y, scale=2)
    patterns = Dict(
        '0' => [(1,1,1), (1,0,1), (1,0,1), (1,0,1), (1,1,1)],
        '1' => [(0,1,0), (1,1,0), (0,1,0), (0,1,0), (1,1,1)],
        '2' => [(1,1,1), (0,0,1), (0,1,0), (1,0,0), (1,1,1)],
        '3' => [(1,1,1), (0,0,1), (0,1,1), (0,0,1), (1,1,1)],
        '4' => [(1,0,1), (1,0,1), (1,1,1), (0,0,1), (0,0,1)],
        '5' => [(1,1,1), (1,0,0), (1,1,1), (0,0,1), (1,1,1)],
        '6' => [(1,1,1), (1,0,0), (1,1,1), (1,0,1), (1,1,1)],
        '7' => [(1,1,1), (0,0,1), (0,1,0), (1,0,0), (1,0,0)],
        '8' => [(1,1,1), (1,0,1), (1,1,1), (1,0,1), (1,1,1)],
        '9' => [(1,1,1), (1,0,1), (1,1,1), (0,0,1), (1,1,1)],
        '.' => [(0,0,0), (0,0,0), (0,0,0), (0,0,0), (0,1,0)],
        '-' => [(0,0,0), (0,0,0), (1,1,1), (0,0,0), (0,0,0)],
        '+' => [(0,0,0), (0,1,0), (1,1,1), (0,1,0), (0,0,0)],
        ' ' => [(0,0,0), (0,0,0), (0,0,0), (0,0,0), (0,0,0)],
        'i' => [(0,1,0), (0,0,0), (0,1,0), (0,1,0), (0,1,0)],
        'c' => [(0,0,0), (1,1,1), (1,0,0), (1,0,0), (1,1,1)],
        '=' => [(0,0,0), (1,1,1), (0,0,0), (1,1,1), (0,0,0)],
    )

    char_pattern = get(patterns, digit, patterns[' '])

    for (y, row) in enumerate(char_pattern)
        for (x, value) in enumerate(row)
            if value == 1
                for dy in 0:(scale-1), dx in 0:(scale-1)
                    pixel_y = base_y + (y-1)*scale + dy
                    pixel_x = base_x + (x-1)*scale + dx
                    if checkbounds(Bool, img, pixel_y, pixel_x)
                        img[pixel_y, pixel_x] = RGB{Float32}(1.0, 1.0, 1.0)
                    end
                end
            end
        end
    end
    return 3 * scale + 1
end

function stamp_param(img, param_name::String, real_val::Float64, imag_val::Float64)
    height, width = size(img)
    stamp_y = height - 80
    stamp_x = 20
    scale = 6

    text = @sprintf("%s=%.3f%+.3fi", param_name, real_val, imag_val)
    for char in text
        stamp_x += draw_digit(img, char, stamp_x, stamp_y, scale)
    end
    return img
end

function stamp_dual_param(img, param1_name::String, param1_val::Float64,
                          param2_name::String, param2_val::Float64)
    height, width = size(img)
    scale = 6

    # First parameter on one line
    stamp_y = height - 120
    stamp_x = 20
    text1 = @sprintf("%s=%.3f", param1_name, param1_val)
    for char in text1
        stamp_x += draw_digit(img, char, stamp_x, stamp_y, scale)
    end

    # Second parameter on second line
    stamp_y = height - 60
    stamp_x = 20
    text2 = @sprintf("%s=%.3f", param2_name, param2_val)
    for char in text2
        stamp_x += draw_digit(img, char, stamp_x, stamp_y, scale)
    end

    return img
end

# ============================================================================
# INTEREST MAP VISUALIZATION
# ============================================================================

function draw_map_char(img, char::Char, base_x::Int, base_y::Int, color::RGB{Float32}, scale::Int=2)
    patterns = Dict(
        '0' => [(1,1,1), (1,0,1), (1,0,1), (1,0,1), (1,1,1)],
        '1' => [(0,1,0), (1,1,0), (0,1,0), (0,1,0), (1,1,1)],
        '2' => [(1,1,1), (0,0,1), (0,1,0), (1,0,0), (1,1,1)],
        '3' => [(1,1,1), (0,0,1), (0,1,1), (0,0,1), (1,1,1)],
        '4' => [(1,0,1), (1,0,1), (1,1,1), (0,0,1), (0,0,1)],
        '5' => [(1,1,1), (1,0,0), (1,1,1), (0,0,1), (1,1,1)],
        '6' => [(1,1,1), (1,0,0), (1,1,1), (1,0,1), (1,1,1)],
        '7' => [(1,1,1), (0,0,1), (0,1,0), (1,0,0), (1,0,0)],
        '8' => [(1,1,1), (1,0,1), (1,1,1), (1,0,1), (1,1,1)],
        '9' => [(1,1,1), (1,0,1), (1,1,1), (0,0,1), (1,1,1)],
        '.' => [(0,0,0), (0,0,0), (0,0,0), (0,0,0), (0,1,0)],
        '-' => [(0,0,0), (0,0,0), (1,1,1), (0,0,0), (0,0,0)],
        '+' => [(0,0,0), (0,1,0), (1,1,1), (0,1,0), (0,0,0)],
        ' ' => [(0,0,0), (0,0,0), (0,0,0), (0,0,0), (0,0,0)],
        # Uppercase letters
        'I' => [(1,1,1), (0,1,0), (0,1,0), (0,1,0), (1,1,1)],
        'M' => [(1,0,1), (1,1,1), (1,0,1), (1,0,1), (1,0,1)],
        'S' => [(0,1,1), (1,0,0), (0,1,0), (0,0,1), (1,1,0)],
        'G' => [(0,1,1), (1,0,0), (1,0,1), (1,0,1), (0,1,1)],
        'R' => [(1,1,0), (1,0,1), (1,1,0), (1,0,1), (1,0,1)],
        'E' => [(1,1,1), (1,0,0), (1,1,0), (1,0,0), (1,1,1)],
        'N' => [(1,0,1), (1,1,1), (1,1,1), (1,0,1), (1,0,1)],
        'T' => [(1,1,1), (0,1,0), (0,1,0), (0,1,0), (0,1,0)],
        'P' => [(1,1,0), (1,0,1), (1,1,0), (1,0,0), (1,0,0)],
        'A' => [(0,1,0), (1,0,1), (1,1,1), (1,0,1), (1,0,1)],
        'O' => [(0,1,0), (1,0,1), (1,0,1), (1,0,1), (0,1,0)],
        'C' => [(0,1,1), (1,0,0), (1,0,0), (1,0,0), (0,1,1)],
        'D' => [(1,1,0), (1,0,1), (1,0,1), (1,0,1), (1,1,0)],
        'L' => [(1,0,0), (1,0,0), (1,0,0), (1,0,0), (1,1,1)],
        'X' => [(1,0,1), (1,0,1), (0,1,0), (1,0,1), (1,0,1)],
        # Lowercase letters
        'i' => [(0,1,0), (0,0,0), (0,1,0), (0,1,0), (0,1,0)],
        'c' => [(0,0,0), (0,1,1), (1,0,0), (1,0,0), (0,1,1)],
        'r' => [(0,0,0), (1,1,1), (1,0,0), (1,0,0), (1,0,0)],
        'e' => [(0,1,0), (1,0,1), (1,1,0), (1,0,0), (0,1,1)],
        'a' => [(0,0,0), (0,1,1), (1,0,1), (1,0,1), (0,1,1)],
        'l' => [(0,1,0), (0,1,0), (0,1,0), (0,1,0), (0,1,0)],
        'm' => [(0,0,0), (1,1,1), (1,0,1), (1,0,1), (1,0,1)],
        'g' => [(0,1,1), (1,0,1), (0,1,1), (0,0,1), (1,1,0)],
        '_' => [(0,0,0), (0,0,0), (0,0,0), (0,0,0), (1,1,1)],
        'o' => [(0,0,0), (0,1,0), (1,0,1), (1,0,1), (0,1,0)],
        'n' => [(0,0,0), (1,1,0), (1,0,1), (1,0,1), (1,0,1)],
        's' => [(0,0,0), (0,1,1), (1,1,0), (0,0,1), (1,1,0)],
        't' => [(0,1,0), (1,1,1), (0,1,0), (0,1,0), (0,0,1)],
        'p' => [(0,0,0), (1,1,0), (1,0,1), (1,1,0), (1,0,0)],
        ':' => [(0,0,0), (0,1,0), (0,0,0), (0,1,0), (0,0,0)],
        '(' => [(0,1,0), (1,0,0), (1,0,0), (1,0,0), (0,1,0)],
        ')' => [(0,1,0), (0,0,1), (0,0,1), (0,0,1), (0,1,0)],
        'x' => [(0,0,0), (1,0,1), (0,1,0), (0,1,0), (1,0,1)],
    )

    char_pattern = get(patterns, char, patterns[' '])

    for (y, row) in enumerate(char_pattern)
        for (x, value) in enumerate(row)
            if value == 1
                for dy in 0:(scale-1), dx in 0:(scale-1)
                    pixel_y = base_y + (y-1)*scale + dy
                    pixel_x = base_x + (x-1)*scale + dx
                    if checkbounds(Bool, img, pixel_y, pixel_x)
                        img[pixel_y, pixel_x] = color
                    end
                end
            end
        end
    end
    return 3 * scale + 1
end

function draw_map_text(img, text::String, start_x::Int, start_y::Int, color::RGB{Float32}, scale::Int=2)
    x = start_x
    for char in text
        x += draw_map_char(img, char, x, start_y, color, scale)
    end
    return x - start_x
end

function create_interest_map(scores::Matrix{Float64}, param_name::String,
                            real_vals::Vector{Float64}, imag_vals::Vector{Float64})
    N = size(scores, 1)

    # Normalize scores for color mapping
    min_score = minimum(scores)
    max_score = maximum(scores)
    score_range = max_score - min_score
    if score_range < 1e-10
        score_range = 1.0
    end

    # Create larger image with margins for labels
    left_margin = 200    # Space for Y-axis labels
    bottom_margin = 180  # Space for X-axis labels
    top_margin = 120     # Space for title
    right_margin = 80    # Space for color bar

    tile_size = 80
    grid_width = N * tile_size
    grid_height = N * tile_size

    img_width = left_margin + grid_width + right_margin
    img_height = top_margin + grid_height + bottom_margin

    img = fill(RGB{Float32}(1.0, 1.0, 1.0), img_height, img_width)

    black = RGB{Float32}(0.0, 0.0, 0.0)
    gray = RGB{Float32}(0.3, 0.3, 0.3)

    # Fill grid cells with colors (magenta=low, cyan=high)
    for i in 1:N
        for j in 1:N
            norm_score = (scores[i, j] - min_score) / score_range

            # Magenta (low) to Cyan (high)
            r = 1.0 - norm_score
            g = norm_score
            b = 1.0

            # Fill tile - i is row (real/y), j is column (imag/x)
            # Map: row i -> real_vals[i], col j -> imag_vals[j]
            y_start = top_margin + (N - i) * tile_size + 1  # Flip so low values at bottom
            y_end = top_margin + (N - i + 1) * tile_size
            x_start = left_margin + (j-1) * tile_size + 1
            x_end = left_margin + j * tile_size

            for y in y_start:y_end
                for x in x_start:x_end
                    if checkbounds(Bool, img, y, x)
                        img[y, x] = RGB{Float32}(r, g, b)
                    end
                end
            end
        end
    end

    # Draw grid lines
    for i in 0:N
        y = top_margin + i * tile_size
        for x in left_margin:(left_margin + grid_width)
            if checkbounds(Bool, img, y, x)
                img[y, x] = gray
            end
        end
    end
    for j in 0:N
        x = left_margin + j * tile_size
        for y in top_margin:(top_margin + grid_height)
            if checkbounds(Bool, img, y, x)
                img[y, x] = gray
            end
        end
    end

    # Draw tick marks and labels on X-axis (imaginary values)
    num_x_ticks = min(5, N)
    tick_indices_x = round.(Int, range(1, N, length=num_x_ticks))
    for idx in tick_indices_x
        x = left_margin + Int(round((idx - 0.5) * tile_size))
        # Draw tick mark
        for y in (top_margin + grid_height):(top_margin + grid_height + 8)
            if checkbounds(Bool, img, y, x)
                img[y, x] = black
            end
        end
        # Draw label
        val = imag_vals[idx]
        label = @sprintf("%.3f", val)
        label_x = x - Int(length(label) * 6)  # Center the label
        label_y = top_margin + grid_height + 20
        draw_map_text(img, label, label_x, label_y, black, 4)
    end

    # X-axis title (imaginary)
    x_title = "$(param_name)_imag"
    title_x = left_margin + Int(grid_width / 2) - Int(length(x_title) * 8)
    title_y = top_margin + grid_height + 80
    draw_map_text(img, x_title, title_x, title_y, black, 4)

    # Draw tick marks and labels on Y-axis (real values)
    num_y_ticks = min(5, N)
    tick_indices_y = round.(Int, range(1, N, length=num_y_ticks))
    for idx in tick_indices_y
        y = top_margin + Int(round((N - idx + 0.5) * tile_size))  # Flip for display
        # Draw tick mark
        for x in (left_margin - 8):left_margin
            if checkbounds(Bool, img, y, x)
                img[y, x] = black
            end
        end
        # Draw label
        val = real_vals[idx]
        label = @sprintf("%.3f", val)
        label_x = left_margin - Int(length(label) * 14) - 15
        label_y = y - 10
        draw_map_text(img, label, max(5, label_x), label_y, black, 4)
    end

    # Y-axis title (real) - draw vertically by positioning each character
    y_title = "$(param_name)_real"
    # Draw title rotated (one char per line)
    char_y = top_margin + Int(grid_height / 2) - Int(length(y_title) * 16)
    for (i, char) in enumerate(y_title)
        draw_map_char(img, char, 20, char_y + (i-1) * 32, black, 4)
    end

    # Title at top
    title = "INTEREST MAP: $(param_name)"
    title_x = left_margin + Int(grid_width / 2) - Int(length(title) * 8)
    draw_map_text(img, title, title_x, 20, black, 4)

    # Score range subtitle
    subtitle = @sprintf("SCORE: %.0f - %.0f", min_score, max_score)
    subtitle_x = left_margin + Int(grid_width / 2) - Int(length(subtitle) * 8)
    draw_map_text(img, subtitle, subtitle_x, 70, gray, 4)

    # Color bar legend at bottom right
    bar_x = left_margin + grid_width + 15
    bar_y_start = top_margin + 20
    bar_height = grid_height - 40
    bar_width = 15

    for i in 0:bar_height
        norm = 1.0 - (i / bar_height)  # Top = high, bottom = low
        r = 1.0 - norm
        g = norm
        b = 1.0
        for x in bar_x:(bar_x + bar_width)
            y = bar_y_start + i
            if checkbounds(Bool, img, y, x)
                img[y, x] = RGB{Float32}(r, g, b)
            end
        end
    end

    # Color bar border
    for x in bar_x:(bar_x + bar_width)
        if checkbounds(Bool, img, bar_y_start, x)
            img[bar_y_start, x] = black
        end
        if checkbounds(Bool, img, bar_y_start + bar_height, x)
            img[bar_y_start + bar_height, x] = black
        end
    end
    for y in bar_y_start:(bar_y_start + bar_height)
        if checkbounds(Bool, img, y, bar_x)
            img[y, bar_x] = black
        end
        if checkbounds(Bool, img, y, bar_x + bar_width)
            img[y, bar_x + bar_width] = black
        end
    end

    return img
end

# ============================================================================
# MONTAGE CREATION
# ============================================================================

function create_montage(output_dir::String, N::Int, param1_name::String,
                       param1_vals::Vector{Float64}, param2_vals::Vector{Float64},
                       tile_size::Int=150, param2_name::String="")
    println("\nCreating montage...")

    # Margins for labels
    left_margin = 80
    bottom_margin = 80
    top_margin = 50
    right_margin = 20

    # Calculate montage dimensions
    montage_width = left_margin + N * tile_size + right_margin
    montage_height = top_margin + N * tile_size + bottom_margin

    montage = fill(RGB{Float32}(1.0, 1.0, 1.0), montage_height, montage_width)

    black = RGB{Float32}(0.0, 0.0, 0.0)
    gray = RGB{Float32}(0.5, 0.5, 0.5)

    # Load and place frames
    # Frame ordering: i=1..N (real), j=1..N (imag) -> frame_num = (i-1)*N + j
    # Display: row increases downward (top=high real), col increases rightward (left=low imag)
    for i in 1:N
        for j in 1:N
            frame_num = (i - 1) * N + j
            frame_path = joinpath(output_dir, "frames", @sprintf("frame_%05d.png", frame_num))

            if isfile(frame_path)
                frame = load(frame_path)
                fh, fw = size(frame)

                # Position: row i maps to display row (N-i+1) so high real at top
                display_row = N - i + 1
                y_start = top_margin + (display_row - 1) * tile_size + 1
                x_start = left_margin + (j - 1) * tile_size + 1

                # Resize frame to tile_size if needed
                for y in 1:tile_size
                    for x in 1:tile_size
                        src_y = clamp(Int(ceil(y * fh / tile_size)), 1, fh)
                        src_x = clamp(Int(ceil(x * fw / tile_size)), 1, fw)

                        my = y_start + y - 1
                        mx = x_start + x - 1
                        if checkbounds(Bool, montage, my, mx)
                            c = frame[src_y, src_x]
                            montage[my, mx] = RGB{Float32}(red(c), green(c), blue(c))
                        end
                    end
                end
            end
        end
    end

    # Draw grid lines
    for i in 0:N
        y = top_margin + i * tile_size
        for x in left_margin:(left_margin + N * tile_size)
            if checkbounds(Bool, montage, y, x)
                montage[y, x] = gray
            end
        end
    end
    for j in 0:N
        x = left_margin + j * tile_size
        for y in top_margin:(top_margin + N * tile_size)
            if checkbounds(Bool, montage, y, x)
                montage[y, x] = gray
            end
        end
    end

    # Draw axis labels
    # X-axis (param2) - at bottom
    num_x_labels = min(5, N)
    label_indices_x = round.(Int, range(1, N, length=num_x_labels))
    for idx in label_indices_x
        x = left_margin + Int((idx - 0.5) * tile_size)
        val = param2_vals[idx]
        label = @sprintf("%.3f", val)
        label_x = x - Int(length(label) * 3)
        label_y = top_margin + N * tile_size + 15
        draw_map_text(montage, label, label_x, label_y, black, 2)
    end

    # X-axis title
    x_title = isempty(param2_name) ? "$(param1_name)_imag" : param2_name
    title_x = left_margin + Int(N * tile_size / 2) - Int(length(x_title) * 4)
    title_y = top_margin + N * tile_size + 45
    draw_map_text(montage, x_title, title_x, title_y, black, 2)

    # Y-axis (param1) - at left
    num_y_labels = min(5, N)
    label_indices_y = round.(Int, range(1, N, length=num_y_labels))
    for idx in label_indices_y
        display_row = N - idx + 1
        y = top_margin + Int((display_row - 0.5) * tile_size)
        val = param1_vals[idx]
        label = @sprintf("%.3f", val)
        label_x = left_margin - Int(length(label) * 7) - 5
        label_y = y - 5
        draw_map_text(montage, label, max(5, label_x), label_y, black, 2)
    end

    # Y-axis title (vertical)
    y_title = isempty(param2_name) ? "$(param1_name)_real" : param1_name
    char_y = top_margin + Int(N * tile_size / 2) - Int(length(y_title) * 8)
    for (i, char) in enumerate(y_title)
        draw_map_char(montage, char, 8, char_y + (i-1) * 16, black, 2)
    end

    # Title
    title_text = isempty(param2_name) ? param1_name[1:end-5] : "$(param1_name) x $(param2_name)"  # Remove _real suffix in single mode
    title = "MONTAGE: $(title_text) $(N)x$(N)"
    title_x = left_margin + Int(N * tile_size / 2) - Int(length(title) * 4)
    draw_map_text(montage, title, title_x, 15, black, 2)

    return montage
end

# ============================================================================
# MAIN
# ============================================================================

function main()
    if length(ARGS) < 8
        println("""
Usage (Single Complex Parameter):
    julia lyapunov_square_high_contrast.jl config.conf method param real_min real_max imag_min imag_max N [--stamp]

Usage (Dual Parameter Mode):
    julia lyapunov_square_high_contrast.jl config.conf method param1 min1 max1 param2 min2 max2 N [--stamp]

Examples:
    julia lyapunov_square_high_contrast.jl config.conf 1 c1 0.0 0.2 -0.15 0.05 12 --stamp
    julia lyapunov_square_high_contrast.jl config.conf 1 const_real -0.25 -0.05 c2_imag -0.3 -0.1 12 --stamp
""")
        exit(1)
    end

    config_file = ARGS[1]
    method = parse(Int, ARGS[2])

    # Detect mode: if ARGS[3] contains "_real" or "_imag", it's dual parameter mode
    dual_mode = occursin("_real", ARGS[3]) || occursin("_imag", ARGS[3])

    if dual_mode
        param1_name = ARGS[3]
        param1_min = parse(Float64, ARGS[4])
        param1_max = parse(Float64, ARGS[5])
        param2_name = ARGS[6]
        param2_min = parse(Float64, ARGS[7])
        param2_max = parse(Float64, ARGS[8])
        N = parse(Int, ARGS[9])
        param_name = "$(param1_name)_x_$(param2_name)"
    else
        param_name = ARGS[3]
        real_min = parse(Float64, ARGS[4])
        real_max = parse(Float64, ARGS[5])
        imag_min = parse(Float64, ARGS[6])
        imag_max = parse(Float64, ARGS[7])
        N = parse(Int, ARGS[8])
        # For compatibility with rest of code
        param1_name = param_name * "_real"
        param1_min = real_min
        param1_max = real_max
        param2_name = param_name * "_imag"
        param2_min = imag_min
        param2_max = imag_max
    end

    enable_stamp = "--stamp" in ARGS

    # Parse --zoom override from command line
    zoom_override = nothing
    for i in 1:length(ARGS)-1
        if ARGS[i] == "--zoom"
            zoom_override = parse(Float64, ARGS[i+1])
            break
        end
    end

    # Load config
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
    c3 = Complex(c3_real, c3_imag)

    cx = get(params, "cx", -1.8)
    cy = get(params, "cy", -2.2)
    zoom = zoom_override !== nothing ? zoom_override : get(params, "zoom", 0.8)

    max_iter = Int(get(params, "max_iterations", 500))
    skip_iter = Int(get(params, "skip_iterations", 20))
    colorscheme_name = string(get(params, "color_scheme", "inferno"))

    # Calculate view bounds
    rw = 4.0 / (width * zoom)
    rcxw = cx + 2.0 * (1.0 - 1.0/zoom)
    rcyw = cy + 2.0 * (1.0 - 1.0/zoom)
    x_min = rcxw + rw
    x_max = rcxw + height * rw
    y_min = rcyw + rw
    y_max = rcyw + width * rw

    # Create output directory
    timestamp = Dates.format(now(), "yyyymmdd_HHMMSS")
    output_dir = "lyapunov_square_$(param_name)_$(N)x$(N)_$(timestamp)"
    mkpath(output_dir)
    mkpath(joinpath(output_dir, "frames"))

    println("=" ^ 60)
    println("Lyapunov Square Grid Explorer")
    println("=" ^ 60)
    if dual_mode
        println("Mode: Dual Parameter")
        println("Row parameter: $param1_name [$param1_min, $param1_max]")
        println("Col parameter: $param2_name [$param2_min, $param2_max]")
    else
        println("Mode: Single Complex Parameter")
        println("Parameter: $(ARGS[3])")
        println("Real range: [$param1_min, $param1_max]")
        println("Imag range: [$param2_min, $param2_max]")
    end
    println("Grid size: $(N)×$(N) = $(N*N) frames")
    println("Output: $output_dir")
    println("=" ^ 60)

    # Generate parameter grid
    param1_vals = range(param1_min, param1_max, length=N)
    param2_vals = range(param2_min, param2_max, length=N)

    # Helper function to update a parameter by name
    function update_param!(pname::String, val::Float64,
                          constant_ref::Ref{Complex{Float64}},
                          c1_ref::Ref{Complex{Float64}},
                          c2_ref::Ref{Complex{Float64}},
                          c3_ref::Ref{Complex{Float64}})
        if pname == "const_real"
            constant_ref[] = Complex(val, imag(constant_ref[]))
        elseif pname == "const_imag"
            constant_ref[] = Complex(real(constant_ref[]), val)
        elseif pname == "c1_real"
            c1_ref[] = Complex(val, imag(c1_ref[]))
        elseif pname == "c1_imag"
            c1_ref[] = Complex(real(c1_ref[]), val)
        elseif pname == "c2_real"
            c2_ref[] = Complex(val, imag(c2_ref[]))
        elseif pname == "c2_imag"
            c2_ref[] = Complex(real(c2_ref[]), val)
        elseif pname == "c3_real"
            c3_ref[] = Complex(val, imag(c3_ref[]))
        elseif pname == "c3_imag"
            c3_ref[] = Complex(real(c3_ref[]), val)
        end
    end

    # Storage for results
    scores = zeros(Float64, N, N)
    results = []

    # Generate frames
    frame_num = 1
    total_frames = N * N

    # Use Ref to allow modification in helper function
    constant_ref = Ref(constant)
    c1_ref = Ref(c1)
    c2_ref = Ref(c2)
    c3_ref = Ref(c3)

    @showprogress "Generating frames..." for i in 1:N
        for j in 1:N
            param1_val = param1_vals[i]
            param2_val = param2_vals[j]

            # Reset to base values
            constant_ref[] = constant
            c1_ref[] = c1
            c2_ref[] = c2
            c3_ref[] = c3

            # Update parameters
            update_param!(param1_name, param1_val, constant_ref, c1_ref, c2_ref, c3_ref)
            update_param!(param2_name, param2_val, constant_ref, c1_ref, c2_ref, c3_ref)

            # Calculate Lyapunov map
            lyap_map = calculate_lyapunov(width, height, constant_ref[], c1_ref[], c2_ref[], c3_ref[],
                                         x_min, x_max, y_min, y_max,
                                         max_iter=max_iter, skip_iter=skip_iter)

            # Apply coloring
            img = adaptive_histogram_stretch(lyap_map, 0.7, colorscheme_name=colorscheme_name)

            # Calculate interest score
            score = calculate_interest_score(img)
            scores[i, j] = score

            # Stamp if requested
            if enable_stamp
                if dual_mode
                    img = stamp_dual_param(img, param1_name, param1_val, param2_name, param2_val)
                else
                    img = stamp_param(img, ARGS[3], param1_val, param2_val)
                end
            end

            # Save frame
            frame_path = joinpath(output_dir, "frames", @sprintf("frame_%05d.png", frame_num))
            save(frame_path, img)

            # Store result
            push!(results, (frame=frame_num, param1=param1_val, param2=param2_val, score=score))

            frame_num += 1
        end
    end

    # Write parameters.csv
    csv_path = joinpath(output_dir, "parameters.csv")
    open(csv_path, "w") do f
        println(f, "frame,$param1_name,$param2_name,interest_score")
        for r in results
            println(f, "$(r.frame),$(r.param1),$(r.param2),$(r.score)")
        end
    end
    println("Saved: $csv_path")

    # Create and save interest map
    interest_map = create_interest_map(scores, param1_name, collect(param1_vals), collect(param2_vals))
    map_path = joinpath(output_dir, "interest_map.png")
    save(map_path, interest_map)
    println("Saved: $map_path")

    # Create hotspots.csv (top 50)
    sorted_results = sort(results, by=x->x.score, rev=true)
    hotspots_path = joinpath(output_dir, "hotspots.csv")
    open(hotspots_path, "w") do f
        println(f, "rank,$param1_name,$param2_name,interest_score")
        for (rank, r) in enumerate(sorted_results[1:min(50, length(sorted_results))])
            println(f, "$rank,$(r.param1),$(r.param2),$(r.score)")
        end
    end
    println("Saved: $hotspots_path")

    # Write summary
    summary_path = joinpath(output_dir, "grid_summary.txt")
    open(summary_path, "w") do f
        println(f, "Lyapunov Square Grid Exploration Summary")
        println(f, "=" ^ 50)
        if dual_mode
            println(f, "Mode: Dual Parameter")
            println(f, "Row parameter: $param1_name [$param1_min, $param1_max]")
            println(f, "Col parameter: $param2_name [$param2_min, $param2_max]")
        else
            println(f, "Mode: Single Complex Parameter")
            println(f, "Parameter: $(ARGS[3])")
            println(f, "Real range: [$param1_min, $param1_max]")
            println(f, "Imag range: [$param2_min, $param2_max]")
        end
        println(f, "Grid size: $(N)×$(N)")
        println(f, "Total frames: $(N*N)")
        println(f, "")
        println(f, "Interest Score Statistics:")
        println(f, "  Min: $(minimum(scores))")
        println(f, "  Max: $(maximum(scores))")
        println(f, "  Mean: $(mean(scores))")
        println(f, "")
        println(f, "Top 10 Hotspots:")
        for (rank, r) in enumerate(sorted_results[1:min(10, length(sorted_results))])
            println(f, "  $rank. $param1_name=$(r.param1), $param2_name=$(r.param2)  score=$(round(r.score, digits=1))")
        end
    end
    println("Saved: $summary_path")

    # Write montage info file (for route scripts compatibility)
    # Use a short name for the info file
    info_name = dual_mode ? "dual" : ARGS[3]
    info_path = joinpath(output_dir, "$(info_name)_montage_info.txt")
    open(info_path, "w") do f
        println(f, "# Montage info for route designer and render scripts")
        println(f, "Param1: $param1_name")
        println(f, "Param1 range: $param1_min to $param1_max")
        println(f, "Param2: $param2_name")
        println(f, "Param2 range: $param2_min to $param2_max")
        println(f, "Grid size: $N")
        println(f, "Config: $config_file")
    end
    println("Saved: $info_path")

    # Create montage
    montage = create_montage(output_dir, N, param1_name, collect(param1_vals), collect(param2_vals), 150, param2_name)
    montage_name = dual_mode ? "dual" : ARGS[3]
    montage_path = joinpath(output_dir, "$(montage_name)_montage.png")
    save(montage_path, montage)
    println("Saved: $montage_path")

    # Also copy to output directory root for route_designer.jl
    cp(montage_path, joinpath(output_dir, "montage.png"), force=true)

    println("\n" * "=" ^ 60)
    println("COMPLETE!")
    println("Output directory: $output_dir")
    println("=" ^ 60)
    println("Files created:")
    println("  - frames/          : $(N*N) individual fractal images")
    println("  - montage.png      : Visual grid of all frames with labels")
    println("  - interest_map.png : Colored interest score visualization")
    println("  - parameters.csv   : Parameter values and scores")
    println("  - hotspots.csv     : Top 50 interesting points")
    println("  - grid_summary.txt : Summary statistics")

    # Open montage on macOS
    if !haskey(ENV, "SUPPRESS_OPEN") && Sys.isapple()
        run(`open $montage_path`)
    end
end

main()

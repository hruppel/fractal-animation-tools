# Fractal Animation Workflow

## Overview

This document describes the complete workflow for exploring fractal parameter space, identifying interesting regions, designing animation routes, and rendering final videos. Developed January 21-22, 2026.

---

## 1. Project Setup

### Create working directory
```bash
cd ~/Desktop
mkdir fractal_project
cd fractal_project
```

### Create configuration file
```bash
cat > config.conf << 'EOF'
# Fractal configuration file
width = 800
height = 800

# Complex coefficients for orange dragon function
const_real = -0.16
const_imag = 0.0
c1_real = 0.1
c1_imag = -0.05
c2_real = -0.1
c2_imag = -0.25
c3_real = 0.33
c3_imag = 0.055

# View bounds
cx = -1.8
cy = -2.2
zoom = 0.8

# Iteration parameters
max_iterations = 500
skip_iterations = 20

# Coloring
color_scheme = inferno
EOF
```

---

## 2. The Orange Dragon Equation

The iteration formula:

z(n+1) = z(n) - [ const + c2*z(n)^2 + c3*erf(|Re(sin(z(n)))|) + c1*z(n)^4 ]

| Coefficient | Default Value | Role |
|-------------|---------------|------|
| const | -0.16 + 0i | Constant offset |
| c1 | 0.1 - 0.05i | Quartic term (z^4) |
| c2 | -0.1 - 0.25i | Quadratic term (z^2) |
| c3 | 0.33 + 0.055i | Error function term |

---

## 3. Parameter Space Exploration

### Generate a parameter grid

The exploration script generates an NxN grid of images varying one complex parameter.

Syntax:
```bash
julia iMap_txt_copy.jl config.conf method param real_min real_max imag_min imag_max N [--stamp]
```

Example - explore c3 parameter:
```bash
julia iMap_txt_copy.jl config.conf 1 c3 0.0 1.5 -0.5 1.0 15
```

This creates:
- frames/ - 225 individual fractal images (15x15)
- montage.png - visual grid of all frames
- interest_map.png - colored grid showing interest scores
- parameters.csv - parameter values and scores
- hotspots.csv - top 50 images ranked by interest

### Understanding the output axes

In the interest_map.png:
- Vertical axis (Y): c3_real
- Horizontal axis (X): c3_imag
Let me know when you've pasted Part 1 and are ready for Part 2.I am ready for Part 26:22 AMPart 2 — paste directly after Part 1:
markdown
---

## 4. Finding Islands of Interest

### Strategy: Wide exploration first

Start with a large parameter range to find all interesting regions:
```bash
julia iMap_txt_copy.jl config.conf 1 c3 0.0 1.5 -0.5 1.0 15
```

### Examine the results
```bash
cat lyapunov_square_c3_15x15_*/hotspots.csv | head -15
```

Look for clusters of high-scoring images at different parameter locations — these are "islands."

### Refine each island

Once you identify an island, zoom in:
```bash
# Island 1 (example)
julia iMap_txt_copy.jl config.conf 1 c3 -0.1 0.5 -0.95 -0.2 15

# Island 2 (example)
julia iMap_txt_copy.jl config.conf 1 c3 0.25 0.75 -0.05 0.35 15

# Island 3 (example)
julia iMap_txt_copy.jl config.conf 1 c3 0.9 1.5 -0.7 -0.1 15
```

### Check if hot zone is centered
```bash
# View top scorers
cat $(ls -dt lyapunov_square_* | head -1)/hotspots.csv | head -10

# View parameter bounds
head -7 $(ls -dt lyapunov_square_* | head -1)/grid_summary.txt
```

If top scorers are at edge values, shift the exploration window in that direction.

---

## 5. Interest Metrics

The interest score combines six metrics:

| Metric | What it measures |
|--------|------------------|
| Laplacian variance | Edge intensity, fine detail |
| Gradient magnitude | Overall contrast |
| Entropy | Variety in pixel distribution |
| Spatial coherence | Clustered vs scattered bright regions |
| Coherent mass | Regions surviving morphological erosion |
| Local structure | Windows with both brightness and variation |

Formula:
```
Score = lap_var * 1e5 + grad_mag * 50 + entropy * 10 
      + coherence * 500 + coherent_mass * 200 + local_structure * 300
```

---

## 6. Route Designer

### Open the route designer
```bash
open ~/Desktop/fractal_project/route_designer.html
```

### Configure parameter bounds

Set these to match your montage:
- Real min (bottom): e.g., -0.1
- Real max (top): e.g., 0.5
- Imag min (left): e.g., -0.95
- Imag max (right): e.g., -0.2
- Grid size: 15

### Design the route

1. Click Load Montage and select a montage.png
2. Click on grid cells to add waypoints (snaps to center)
3. Green dot = start, blue = intermediate, red = end
4. Red line shows the path

### Save the route

Click Copy to Clipboard or Download .txt, then save:
```bash
cat > island1_route.txt << 'EOF'
# Fractal Route
# c3_real, c3_imag
0.020000, -0.700000
0.060000, -0.700000
0.100000, -0.700000
0.140000, -0.650000
0.180000, -0.600000
EOF
```

## 7. Rendering the Animation

### Render frames

Syntax:
```bash
julia render_route.jl config.conf route.txt [--frames-per-segment N]
```

Quick test (fewer frames):
```bash
julia render_route.jl config.conf island1_route.txt --frames-per-segment 30
```

Full render:
```bash
julia render_route.jl config.conf island1_route.txt --frames-per-segment 150
```

### Create video with ffmpeg
```bash
cd route_render_YYYYMMDD_HHMMSS
ffmpeg -framerate 30 -i frames/frame_%05d.png -c:v libx264 -pix_fmt yuv420p animation.mp4
```

### View the result
```bash
open animation.mp4
```

---

## 8. Complete Example Session
```bash
# Setup
cd ~/Desktop/fractal_project

# Wide exploration
julia iMap_txt_copy.jl config.conf 1 c3 0.0 1.5 -0.5 1.0 15

# Check results
cat lyapunov_square_c3_15x15_*/hotspots.csv | head -10

# Refine Island 1
julia iMap_txt_copy.jl config.conf 1 c3 -0.1 0.5 -0.95 -0.2 15

# Design route (in browser)
open route_designer.html

# Save route to file (copy from route designer output)

# Render (test)
julia render_route.jl config.conf island1_route.txt --frames-per-segment 30

# Create video
ffmpeg -framerate 30 -i route_render_*/frames/frame_%05d.png -c:v libx264 -pix_fmt yuv420p test_animation.mp4

# View
open test_animation.mp4

# If satisfied, full render
julia render_route.jl config.conf island1_route.txt --frames-per-segment 150
```

---

## 9. Files Reference

| File | Purpose |
|------|---------|
| config.conf | Base parameters for fractal generation |
| iMap_txt_copy.jl | Parameter grid exploration script |
| render_route.jl | Route rendering script |
| route_designer.html | Visual route design tool |
| *_route.txt | Saved waypoint files |

---

## 10. Tips

- Start wide, then refine — don't zoom in too quickly
- Check hotspots.csv — if top scores are at edge values, shift the window
- Test renders first — use --frames-per-segment 30 before full renders
- Save routes — the route designer doesn't persist; always save to .txt
- Trust your eyes — the interest metric is a guide, not gospel
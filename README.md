# Lorenz Attractor & Mandelbrot Explorer

Two GPU/CPU-accelerated scientific visualisations in Python.

---

## Setup

Install everything in one command:

```
pip install -r requirements.txt
```

> **Note on numba:** the first run of `mandelbrot.py` will be slower than usual
> because numba compiles the render function to native code on first call.
> Every subsequent run (or zoom) will be fast.

---

## 1 · Lorenz Attractor — `lorenz_attractor.py`

A real-time 3D animation of the Lorenz strange attractor rendered on your GPU
via PyQtGraph + OpenGL. Achieves 200–600 FPS on typical hardware.
PyQtGraph + OpenGL used for faster rendering comapred to matplotlib that maxes
out at 30 FPS.


### What is the Lorentz Attractor?

The Lorenz system is a set of three coupled nonlinear differential equations first studied by meteorologist Edward Lorenz 
in 1963 while working on simplified models of atmospheric convection (heat-driven fluid motion in the atmosphere).

Lorenz discovered the system while running numerical weather simulations on an early computer. 
He noticed something surprising: when he reran a simulation using slightly rounded initial values 
(for example, printing 0.506127 as 0.506), the long-term result diverged completely from the original.

This revealed a fundamental property of chaotic systems: extreme sensitivity to initial conditions, 
later popularized as the butterfly effect. In such systems, tiny differences at the start grow exponentially 
over time, making long-term prediction effectively impossible even though the system itself is fully deterministic.

The system is defined by three coupled differential equations:

$$\frac{dx}{dt} = \sigma (y - x), \frac{dy}{dt} = x(\rho - z) - y, \frac{dz}{dt} = xy - \beta z$$

with the classical chaotic parameters being: $ρ = 28$, $σ = 10$, $β = 8/3$

When Lorenz plotted the numerical solution in phase space, instead of converging to a fixed point or repeating 
cycle, the trajectory formed a complex, butterfly-shaped structure that never intersects itself.

This structure is known as a strange attractor, meaning:

 - trajectories are pulled toward a bounded region of space
 - the motion never becomes periodic or stable
 - the structure has fractal-like detail at all scales

The Lorenz attractor is one of the earliest and most important examples of deterministic chaos, 
showing that deterministic equations can still produce behavior that is practically unpredictable over long time scales.


### Controls

| Key / Input     | Action                        |
|-----------------|-------------------------------|
| Mouse drag      | Rotate the view freely        |
| Scroll wheel    | Zoom in / out                 |
| `R`             | Toggle auto-rotate ON / OFF   |
| `Space`         | Pause / resume animation      |

FPS is shown live in the title bar.

---

## 2 · Mandelbrot Explorer — `Mandelbrot_fractal.py`

An interactive Mandelbrot set renderer with smooth colouring, supersampling,
and automatic iteration scaling as you zoom. Runs on CPU cores in parallel
via numba's `@njit(parallel=True)`.

### What is the Mandelbrot set?

The Mandelbrot set is the set of complex numbers `c` for which the sequence
`z → z² + c` (starting from z = 0) stays bounded forever. 
In other words, for each complex number c, we repeatedly apply the rule:
$$
z_{n+1} = z_n^2 + c,\quad z_0 = 0
$$
and observe what happens to the values of $z_{n}$. Some values of c produce sequences 
that remain bounded forever, while others quickly grow without limit. 
The Mandelbrot set consists exactly of those “stable” values of c.

Geometrically, you can think of this as exploring which complex numbers 
produce stable behavior under iteration and which lead to explosive, chaotic growth. 
Each point in the complex plane is tested independently, and its behavior determines 
whether it belongs to the set.

Although the rule is extremely simple, the resulting boundary between 
stable and unstable regions is infinitely complex.

Points inside the Mandelbrot set are typically colored black because 
they do not escape (at least within the chosen iteration limit). 
Points outside the set are colored based on how quickly the sequence diverges, 
a method known as the escape-time algorithm. Faster divergence produces 
lighter or more intense colors, while slower divergence produces darker shades.

What makes the Mandelbrot set remarkable is the structure of its boundary. 
No matter how far you zoom in, you continue to find increasingly intricate 
patterns that resemble the whole set in smaller and distorted forms. 
This property is known as self-similarity, and it is a defining feature of fractals.

In essence, the Mandelbrot set shows how a very simple nonlinear 
iteration can generate infinitely rich and detailed structure from 
the boundary between stability and chaos.


### Controls

| Input           | Action                        |
|-----------------|-------------------------------|
| Left click      | Zoom in  (6.7× per click)     |
| Right click     | Zoom out                      |

Iteration count scales automatically with zoom depth so detail stays sharp
no matter how far in you go.

---

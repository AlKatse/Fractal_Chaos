import matplotlib
matplotlib.use('TkAgg')
import numpy as np
import matplotlib.pyplot as plt
from numba import njit, prange
from matplotlib.colors import LinearSegmentedColormap

@njit(parallel=True) #parallelization of job in the cores
def render_smooth_mandel(xmin, xmax, ymin, ymax, width, height, max_iter):
    result = np.zeros((height, width), dtype=np.float64)

    #pixel length range for x and y axes
    dx = (xmax - xmin) / width
    dy = (ymax - ymin) / height

    ss = 2 #supersampling for each pixel. Chosen to balance between speed and quality of approx.

    #prange for parallelization of range loop by numba
    for py in prange(height):
        for px in range(width):
            total_smooth = 0.0
            for sx in range(ss):
                for sy in range(ss):
                    cr = xmin + (px + (sx + 0.5) / ss) * dx #real part of c - x axis coordinate
                    ci = ymin + (py + (sy + 0.5) / ss) * dy #imaginary part of c - y axis coordinate

                    #skipping escaping points
                    y2 = ci * ci
                    q = (cr - 0.25)**2 + y2
                    if q * (q + (cr - 0.25)) < 0.25 * y2 or (cr + 1)**2 + y2 < 0.0625:
                        continue

                    zr, zi = 0.0, 0.0
                    zr2, zi2 = 0.0, 0.0
                    iteration = 0

                    while zr2 + zi2 <= 4096.0 and iteration < max_iter:
                        zi = 2.0 * zr * zi + ci #imaginary part of (zr + zi·i)² when expanded
                        zr = zr2 - zi2 + cr #The real part of (zr + zi·i)² is zr² - zi². We already have zr2 - zi2

                        #compute squares for while loop condition and for next iteration
                        zr2 = zr * zr
                        zi2 = zi * zi
                        iteration += 1

                    #Smooth colouring for escaped points. The ones inside Mandelbrot set remain black
                    if iteration < max_iter:
                        log_zn = np.log(zr2 + zi2) / 2.0 #magnitude of z -> log-space for exponential growth
                        nu = np.log(log_zn / np.log(2.0)) / np.log(2.0)
                        total_smooth += iteration + 1 - nu
            
            result[py, px] = total_smooth / (ss * ss)
    return result

def get_ultra_palette():
    colors = [(0.0, "#00071a"), (0.02, "#520040"), (0.05, "#0066ff"), 
              (0.10, "#ffffff"), (0.20, "#ff8800"), (0.50, "#440000"), (1.0, "#1A9E76")]
    return LinearSegmentedColormap.from_list('ultra', colors, N=4096)

# --- UI & INTERACTION ---
view = np.array([-2.1, 0.6, -1.2, 1.2])
max_iter = 100
cmap = get_ultra_palette()

fig, ax = plt.subplots(figsize=(12, 9), facecolor='black')
plt.subplots_adjust(0,0,1,1)

def do_render():
    return render_smooth_mandel(view[0], view[1], view[2], view[3], 2400, 1800, max_iter)

# Initial Render
data = do_render()
img = ax.imshow(data, extent=view, cmap=cmap, origin='lower', interpolation='lanczos')
ax.axis('off')

def update_view():
    new_data = do_render()
    img.set_data(new_data)
    img.set_extent(view)
    if np.any(new_data > 0):
        img.set_clim(0, np.percentile(new_data[new_data > 0], 99.5))
    fig.canvas.draw_idle()

def on_click(event):
    global max_iter
    if event.inaxes != ax: return
    
    cx, cy = event.xdata, event.ydata
    w, h = view[1] - view[0], view[3] - view[2]
    
    # Left click to zoom in, Right click to zoom out
    factor = 0.15 if event.button == 1 else 6.0
    
    view[0], view[1] = cx - w*factor/2, cx + w*factor/2
    view[2], view[3] = cy - h*factor/2, cy + h*factor/2
    
    # Scale iterations with zoom depth
    zoom_depth = 1.0 / (view[1] - view[0])
    max_iter = int(300 + 300 * np.log10(zoom_depth + 1))

    print(f"Zooming to: {view[0]:.4f}, {view[2]:.4f} | Iterations: {max_iter}")
    update_view()

fig.canvas.mpl_connect('button_press_event', on_click)
print("Interface Ready. Click to zoom!")
plt.show()
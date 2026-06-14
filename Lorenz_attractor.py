"""
Lorenz Attractor — GPU-accelerated via PyQtGraph + OpenGL
===========================================================

CONTROLS:
  Mouse drag    —> rotate the view
  Scroll wheel  —> zoom in / out
  R             —> toggle auto-rotate ON / OFF  (default: OFF)
  Space         —> pause / resume animation

FPS shown live in the title bar

===========================================================
"""

import os, sys, time
os.environ.setdefault("PYQTGRAPH_QT_LIB", "PyQt5")

import numpy as np
from scipy.integrate import odeint

import pyqtgraph as pg
import pyqtgraph.opengl as gl
from pyqtgraph.Qt import QtCore, QtWidgets, QtGui


# ── Lorenz ODE ────────────────────────────────────────────────────────────────
def lorenz(state, t, sigma=10.0, rho=28.0, beta=8.0 / 3.0):
    x, y, z = state
    return [sigma * (y - x), x * (rho - z) - y, x * y - beta * z]


#Solution of the trajectory
print("Solving Lorenz system…")
time_frame_steps = np.linspace(0, 200, 20_000)
traj = odeint(lorenz, y0=[1.0, 1.0, 1.0], t=time_frame_steps).astype(np.float32) #20,00 points with 3 dimensions
N = len(traj) #=20,000 by default based on time_frame_steps

#centering on the mean point of the axes (0,0,0)
center = traj.mean(axis=0) #mean point per axis
pts = (traj - center).astype(np.float32)

#Computation of colour arrays. Once computed and sent to GPU.
t_norm  = np.linspace(0, 1, N, dtype=np.float32)
ghost_c = np.empty((N, 4), dtype=np.float32) #Per time point, 3 color points and 1 transparency (R,G,B,A)
ghost_c[:, 0] = t_norm #red increase stepwise
ghost_c[:, 1] = 1.0 - t_norm * 0.6 #green decrease stepwise
ghost_c[:, 2] = 1.0
ghost_c[:, 3] = 0.12   #very faint outline for background

TRAIL_LEN    = 600
trail_alpha  = np.linspace(0.0, 1.0, TRAIL_LEN, dtype=np.float32) ** 2
trail_colors = np.empty((TRAIL_LEN, 4), dtype=np.float32)
trail_colors[:, 0] = np.linspace(0.0, 0.8, TRAIL_LEN)
trail_colors[:, 1] = np.linspace(1.0, 0.0, TRAIL_LEN)
trail_colors[:, 2] = 1.0
trail_colors[:, 3] = trail_alpha


#Subclass GLViewWidget to intercept key presses
class LorenzView(gl.GLViewWidget):
    """GLViewWidget with R (rotate toggle) and Space (pause) key support."""

    def __init__(self, auto_rotate, paused):
        super().__init__()
        self._auto_rotate = auto_rotate   # shared mutable list[bool]
        self._paused      = paused

    def keyPressEvent(self, event):
        key = event.key()
        if key == QtCore.Qt.Key.Key_R:
            self._auto_rotate[0] = not self._auto_rotate[0] #turn it into the opposite of what it currently is
            state = "ON" if self._auto_rotate[0] else "OFF"
            print(f"[Lorenz] Auto-rotate {state}")
        elif key == QtCore.Qt.Key.Key_Space:
            self._paused[0] = not self._paused[0]
            state = "PAUSED" if self._paused[0] else "RUNNING"
            print(f"[Lorenz] Animation {state}")
        else:
            super().keyPressEvent(event)   # pass everything else through


#Create the Qt app + window instances. Do it before calling the func, because the func builds on it
app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv)
pg.setConfigOptions(antialias=True)

auto_rotate = [False]
paused      = [False]

w = LorenzView(auto_rotate, paused)
w.setWindowTitle("Lorenz Attractor  |  GPU accelerated  |  R = rotate  |  Space = pause")
w.resize(1400, 1000)
w.setBackgroundColor((0, 0, 0, 255))
w.show()
w.setCameraParams(distance=120, elevation=22, azimuth=-60)


#Define XYZ Axes
#GLAxisItem draws the three coloured axis lines
axis_scale = 25.0
axes = gl.GLAxisItem(size=QtGui.QVector3D(axis_scale, axis_scale, axis_scale),
                     antialias=True)
w.addItem(axes)

#Axis label positioning
def make_label(text, pos, color):
    lbl = gl.GLTextItem()
    lbl.setData(
        pos=np.array(pos, dtype=np.float32),
        text=text,
        color=QtGui.QColor(*color),
        font=QtGui.QFont("Arial", 14, QtGui.QFont.Weight.Bold),
    )
    return lbl

#Change axes label positioning according to the axis_scale value
label_offset = axis_scale + 3.0
w.addItem(make_label("X",[label_offset, 0, 0],(0, 120, 255, 255)))
w.addItem(make_label("Y",[0, label_offset, 0],(255, 255, 0, 255)))
w.addItem(make_label("Z",[0, 0, label_offset],(0, 255, 0, 255)))


#Addition of background trail
ghost = gl.GLLinePlotItem(pos=pts, color=ghost_c,
                          width=1.0, antialias=True)
w.addItem(ghost)

#Addition of the trail
trail_pos = np.tile(pts[0], (TRAIL_LEN, 1)).astype(np.float32)
trail = gl.GLLinePlotItem(pos=trail_pos, color=trail_colors,
                          width=2.8, antialias=True)
w.addItem(trail)

#Addition of the moving point
dot = gl.GLScatterPlotItem(
    pos=pts[0:1],
    color=np.array([[1.0, 1.0, 1.0, 0.95]], dtype=np.float32),
    size=10, pxMode=True
)
w.addItem(dot)


#Animation state
STEP    = 4
frame   = [0]
azimuth = [-60.0]

#Update is the main animation function. Updates the visual stepwise
#frame by frame, both for point moving and trail
def update():
    if paused[0]:
        return

    fi    = frame[0]
    start = max(0, fi - TRAIL_LEN + 1)
    seg   = pts[start : fi + 1]

    n = len(seg)
    if n < TRAIL_LEN:
        pad   = np.tile(seg[0], (TRAIL_LEN - n, 1))
        seg_p = np.vstack([pad, seg])
    else:
        seg_p = seg

    trail.setData(pos=np.ascontiguousarray(seg_p))
    dot.setData(pos=pts[fi : fi + 1])

    if auto_rotate[0]:
        azimuth[0] = (azimuth[0] + 0.10) % 360
        w.setCameraParams(azimuth=azimuth[0])

    frame[0] = (fi + STEP) % N


#FPS counter in title bar
t_last    = [time.perf_counter()]
fps_count = [0]

def count_fps():
    fps_count[0] += 1
    now = time.perf_counter()
    dt  = now - t_last[0]

    if dt >= 1.0:
        fps = fps_count[0] / dt
        rot = "rotate ON" if auto_rotate[0] else "rotate OFF"
        w.setWindowTitle(
            f"Lorenz Attractor  |  {fps:.0f} FPS  |  R={rot}  |  Space=pause  |  drag/scroll"
        )
        fps_count[0] = 0
        t_last[0] = now


#Set timers for Frame rate
anim_timer = QtCore.QTimer()
anim_timer.setInterval(0)
anim_timer.timeout.connect(update)
anim_timer.start()

fps_timer = QtCore.QTimer()
fps_timer.setInterval(0)
fps_timer.timeout.connect(count_fps)
fps_timer.start()


# ── Launch ────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    if (sys.flags.interactive != 1) or not hasattr(QtCore, "PYQT_VERSION"):
        QtWidgets.QApplication.instance().exec_()
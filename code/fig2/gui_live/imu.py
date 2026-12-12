import numpy as np
import pyqtgraph as pg
from config import ACC_SCALE_G, GYRO_SCALE_DPS
class OrientationTracker:
    def __init__(self, alpha=0.96):
        self.alpha = alpha
        self.yaw = 0.0
        self.roll = 0.0
        self.pitch = 0.0
        self.zero_refs = {'yaw': 0.0, 'roll': 0.0, 'pitch': 0.0}
        self.signs = {'yaw': 1.0, 'roll': 1.0, 'pitch': 1.0}

    def update(self, ax, ay, az, gx, gy, gz, dt):
        acc_x = ax * ACC_SCALE_G
        acc_y = ay * ACC_SCALE_G
        acc_z = az * ACC_SCALE_G

        gyro_x = gx * GYRO_SCALE_DPS
        gyro_y = gy * GYRO_SCALE_DPS
        gyro_z = gz * GYRO_SCALE_DPS

        denom = np.sqrt(acc_y ** 2 + acc_z ** 2) + 1e-6
        roll_acc = np.degrees(np.arctan2(acc_y, acc_z))
        pitch_acc = np.degrees(np.arctan2(-acc_x, denom))

        roll_pred = self.roll + gyro_x * dt
        pitch_pred = self.pitch + gyro_y * dt
        yaw_pred = (self.yaw + gyro_z * dt) % 360.0

        self.roll = self.alpha * roll_pred + (1 - self.alpha) * roll_acc
        self.pitch = self.alpha * pitch_pred + (1 - self.alpha) * pitch_acc
        self.yaw = yaw_pred

        return self.yaw, self.roll, self.pitch

    def set_sign(self, axis, sign):
        if axis in self.signs:
            self.signs[axis] = 1.0 if sign >= 0 else -1.0

    def set_zero_reference(self, yaw, roll, pitch):
        self.zero_refs['yaw'] = yaw
        self.zero_refs['roll'] = roll
        self.zero_refs['pitch'] = pitch

    def clear_zero_reference(self):
        for key in self.zero_refs:
            self.zero_refs[key] = 0.0

    def apply_reference(self, yaw, roll, pitch):
        yaw_adj = self._wrap_signed((yaw - self.zero_refs['yaw']) * self.signs['yaw'])
        roll_adj = (roll - self.zero_refs['roll']) * self.signs['roll']
        pitch_adj = (pitch - self.zero_refs['pitch']) * self.signs['pitch']
        return yaw_adj, roll_adj, pitch_adj

    @staticmethod
    def _wrap_signed(angle):
        value = (angle + 180.0) % 360.0 - 180.0
        return value


class SimpleOrientationView(pg.PlotWidget):
    def __init__(self):
        super().__init__()
        self.setMinimumHeight(220)
        self.setBackground('#FFFFFF')
        self.hideAxis('left')
        self.hideAxis('bottom')
        self.setAspectLocked(True)
        self.setRange(xRange=(-1.3, 1.3), yRange=(-1.1, 1.1))

        theta = np.linspace(0, 2 * np.pi, 256)
        self.base_ring = np.vstack([
            0.95 * np.cos(theta),
            0.65 * np.sin(theta),
            np.zeros_like(theta)
        ]).T

        self.base_axes = {
            'yaw': np.array([[0, 0, 0], [0, 0, 1.1]]),
            'roll': np.array([[0, 0, 0], [1.1, 0, 0]]),
            'pitch': np.array([[0, 0, 0], [0, 1.1, 0]])
        }

        self.ring_plot = self.plot(pen=pg.mkPen('#000000', width=2))
        self.yaw_line = self.plot(pen=pg.mkPen('#7E57C2', width=4))
        self.roll_line = self.plot(pen=pg.mkPen('#FF8A65', width=3))
        self.pitch_line = self.plot(pen=pg.mkPen('#26A69A', width=3))
        self.update_orientation(0.0, 0.0, 0.0)

    def _rotation_matrix(self, yaw_deg, pitch_deg, roll_deg):
        yaw = np.radians(yaw_deg)
        pitch = np.radians(pitch_deg)
        roll = np.radians(roll_deg)

        cz, sz = np.cos(yaw), np.sin(yaw)
        cy, sy = np.cos(pitch), np.sin(pitch)
        cx, sx = np.cos(roll), np.sin(roll)

        Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
        Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
        Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
        return Rz @ Ry @ Rx

    def _project(self, pts):
        px = pts[:, 0] + pts[:, 2] * 0.35
        py = pts[:, 1] - pts[:, 2] * 0.45
        return px, py

    def update_orientation(self, yaw, roll, pitch):
        rot = self._rotation_matrix(yaw, pitch, roll)
        ring_pts = self.base_ring @ rot.T
        x, y = self._project(ring_pts)
        self.ring_plot.setData(x, y)

        axes = {
            'yaw': self.yaw_line,
            'roll': self.roll_line,
            'pitch': self.pitch_line
        }
        for key, line in axes.items():
            pts = self.base_axes[key] @ rot.T
            px, py = self._project(pts)
            line.setData(px, py)


# ================= Global instances =================
tracker = OrientationTracker(alpha=0.96)

# orientation_view is created lazily (by mainwindow or the caller)
orientation_view = None

def init_imu_view(view_widget):
    """Initialize the global orientation_view"""
    global orientation_view
    orientation_view = view_widget


# ================= IMU data processing =================
def process_imu(ax, ay, az, gx, gy, gz):
    """Process 50 Hz IMU data - complementary fusion only, no GUI update (the 30 Hz timer handles that)"""
    global tracker
    
    dt = 0.02  # 50 Hz -> 20 ms
    
    # Complementary-filter fusion (accelerometer + gyroscope)
    # Do not touch orientation_view here; only update the tracker's internal state
    tracker.update(
        ax, ay, az,
        gx, gy, gz,
        dt
    )

def get_raw_orientation():
    global tracker
    if tracker is None:
        return 0.0, 0.0, 0.0
    return tracker.yaw, tracker.roll, tracker.pitch
def get_current_orientation():
    """Get the current orientation (for the GUI 30 Hz timer)"""
    global tracker
    
    if tracker is None:
        return 0.0, 0.0, 0.0
    
    # Raw orientation
    yaw = tracker.yaw
    roll = tracker.roll
    pitch = tracker.pitch
    
    # Apply the user-configured zero reference and sign inversion
    yaw_adj, roll_adj, pitch_adj = tracker.apply_reference(yaw, roll, pitch)
    
    return yaw_adj, roll_adj, pitch_adj


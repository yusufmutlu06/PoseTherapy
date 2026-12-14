import numpy as np

class AngleCalculator:
    def __init__(self, smoothing_factor=0.35):
        self.alpha = smoothing_factor
        self.smoothed_angles = {}

    def calculate_3d_angle(self, a, b, c):
        ba = np.array([a['x'] - b['x'], a['y'] - b['y'], a['z'] - b['z']], dtype=np.float32)
        bc = np.array([c['x'] - b['x'], c['y'] - b['y'], c['z'] - b['z']], dtype=np.float32)
        norm_ba = np.linalg.norm(ba)
        norm_bc = np.linalg.norm(bc)
        if norm_ba < 1e-6 or norm_bc < 1e-6:
            return 0.0
        cosine = np.dot(ba, bc) / (norm_ba * norm_bc)
        cosine = np.clip(cosine, -1.0, 1.0)
        return float(np.degrees(np.arccos(cosine)))

    def calculate_2d_angle(self, a, b, c):
        ba = np.array([a['x'] - b['x'], a['y'] - b['y']], dtype=np.float32)
        bc = np.array([c['x'] - b['x'], c['y'] - b['y']], dtype=np.float32)
        norm_ba = np.linalg.norm(ba)
        norm_bc = np.linalg.norm(bc)
        if norm_ba < 1e-6 or norm_bc < 1e-6:
            return 0.0
        cosine = np.dot(ba, bc) / (norm_ba * norm_bc)
        cosine = np.clip(cosine, -1.0, 1.0)
        return float(np.degrees(np.arccos(cosine)))

    def reset(self):
        self.smoothed_angles.clear()

    def smooth_angle(self, name, raw_value):
        if name not in self.smoothed_angles:
            self.smoothed_angles[name] = raw_value
        else:
            self.smoothed_angles[name] = self.alpha * raw_value + (1.0 - self.alpha) * self.smoothed_angles[name]
        return self.smoothed_angles[name]

    def get_torso_height(self, landmarks):
        mid_sh_x = (landmarks[11]['x'] + landmarks[12]['x']) / 2.0
        mid_sh_y = (landmarks[11]['y'] + landmarks[12]['y']) / 2.0
        mid_hip_x = (landmarks[23]['x'] + landmarks[24]['x']) / 2.0
        mid_hip_y = (landmarks[23]['y'] + landmarks[24]['y']) / 2.0
        return max(0.08, float(np.hypot(mid_sh_x - mid_hip_x, mid_sh_y - mid_hip_y)))

    def get_trunk_lateral_tilt(self, landmarks):
        l_sh = landmarks[11]
        r_sh = landmarks[12]
        l_hip = landmarks[23]
        r_hip = landmarks[24]
        mid_sh_x = (l_sh['x'] + r_sh['x']) / 2.0
        mid_sh_y = (l_sh['y'] + r_sh['y']) / 2.0
        mid_hip_x = (l_hip['x'] + r_hip['x']) / 2.0
        mid_hip_y = (l_hip['y'] + r_hip['y']) / 2.0
        dx = mid_sh_x - mid_hip_x
        dy = mid_hip_y - mid_sh_y
        angle = np.degrees(np.arctan2(dx, dy + 1e-6))
        return abs(float(angle))

    def get_shoulder_level_tilt(self, landmarks):
        l_sh = landmarks[11]
        r_sh = landmarks[12]
        dy = abs(l_sh['y'] - r_sh['y'])
        dx = abs(l_sh['x'] - r_sh['x']) + 1e-6
        angle = np.degrees(np.arctan2(dy, dx))
        return float(angle)

    def get_symmetry_difference(self, val_right, val_left):
        return abs(float(val_right - val_left))

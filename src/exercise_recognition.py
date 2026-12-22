import os
import math
from collections import deque, Counter
import numpy as np
import torch
from src.angle_calculator import AngleCalculator
from src.models.cnn_model import Rehab1DCNN

LIVE_CLASSES = [
    "Shoulder Abduction",
    "Shoulder Flexion",
    "Shoulder Extension",
    "Shoulder Rotation",
    "Shoulder Scaption",
    "Wall Slide",
    "Biceps Curl",
    "Triceps Extension",
    "Squat",
    "Forward Lunge",
    "Side Lunge",
    "Single Leg Balance",
    "Standing Hip Abduction",
    "Straight Leg Raise",
    "Calf Raise",
    "Sit to Stand",
    "Sabit / Beklemede"
]

def extract_pose_features(lm, calc=None):
    if calc is None:
        calc = AngleCalculator()
    r_sh, l_sh = lm[12], lm[11]
    r_el, l_el = lm[14], lm[13]
    r_wr, l_wr = lm[16], lm[15]
    r_hip, l_hip = lm[24], lm[23]
    r_knee, l_knee = lm[26], lm[25]
    r_ank, l_ank = lm[28], lm[27]
    r_heel, l_heel = lm[30], lm[29]
    r_toe, l_toe = lm[32], lm[31]
    nose = lm[0]

    torso_h = calc.get_torso_height(lm)
    upper_r = max(0.05, math.hypot(r_el['x'] - r_sh['x'], r_el['y'] - r_sh['y']))
    upper_l = max(0.05, math.hypot(l_el['x'] - l_sh['x'], l_el['y'] - l_sh['y']))

    r_sh_ang = calc.calculate_2d_angle(r_el, r_sh, r_hip) / 180.0
    l_sh_ang = calc.calculate_2d_angle(l_el, l_sh, l_hip) / 180.0
    r_el_ang = calc.calculate_2d_angle(r_wr, r_el, r_sh) / 180.0
    l_el_ang = calc.calculate_2d_angle(l_wr, l_el, l_sh) / 180.0
    r_hip_ang = calc.calculate_2d_angle(r_sh, r_hip, r_knee) / 180.0
    l_hip_ang = calc.calculate_2d_angle(l_sh, l_hip, l_knee) / 180.0
    r_knee_ang = calc.calculate_2d_angle(r_hip, r_knee, r_ank) / 180.0
    l_knee_ang = calc.calculate_2d_angle(l_hip, l_knee, l_ank) / 180.0
    r_hip_abd = calc.calculate_2d_angle(r_knee, r_hip, l_hip) / 180.0
    l_hip_abd = calc.calculate_2d_angle(l_knee, l_hip, r_hip) / 180.0

    trunk_tilt = calc.get_trunk_lateral_tilt(lm) / 90.0
    sh_w = abs(r_sh['x'] - l_sh['x']) / torso_h
    hip_w = abs(r_hip['x'] - l_hip['x']) / torso_h

    r_wr_dx = abs(r_wr['x'] - r_sh['x']) / torso_h
    r_wr_dy = (r_sh['y'] - r_wr['y']) / torso_h
    r_wr_dz = (r_wr['z'] - r_sh['z']) / torso_h
    l_wr_dx = abs(l_wr['x'] - l_sh['x']) / torso_h
    l_wr_dy = (l_sh['y'] - l_wr['y']) / torso_h
    l_wr_dz = (l_wr['z'] - l_sh['z']) / torso_h

    r_rot_x = abs(r_wr['x'] - r_el['x']) / upper_r
    l_rot_x = abs(l_wr['x'] - l_el['x']) / upper_l

    ank_dx = abs(r_ank['x'] - l_ank['x']) / torso_h
    ank_dy = abs(r_ank['y'] - l_ank['y']) / torso_h
    heel_lift = max(0.0, r_toe['y'] - r_heel['y'], l_toe['y'] - l_heel['y']) / torso_h

    mid_sh_x = (r_sh['x'] + l_sh['x']) / 2.0
    face_sign = 1.0 if nose['x'] >= mid_sh_x else -1.0
    r_arm_dir = ((r_wr['x'] - r_sh['x']) * face_sign) / torso_h
    l_arm_dir = ((l_wr['x'] - l_sh['x']) * face_sign) / torso_h

    feats = np.array([
        r_sh_ang, l_sh_ang, r_el_ang, l_el_ang,
        r_hip_ang, l_hip_ang, r_knee_ang, l_knee_ang,
        r_hip_abd, l_hip_abd, trunk_tilt, sh_w, hip_w,
        r_wr_dx, r_wr_dy, r_wr_dz,
        l_wr_dx, l_wr_dy, l_wr_dz,
        r_rot_x, l_rot_x, ank_dx, ank_dy, heel_lift,
        r_arm_dir, l_arm_dir
    ], dtype=np.float32)
    return np.clip(feats, -4.0, 4.0)

def mirror_pose_features(seq):
    swapped = seq.copy()
    pairs = [
        (0, 1), (2, 3), (4, 5), (6, 7), (8, 9),
        (13, 16), (14, 17), (15, 18), (19, 20), (24, 25)
    ]
    for a, b in pairs:
        swapped[:, a], swapped[:, b] = seq[:, b], seq[:, a]
    return swapped

class ExerciseRecognition:
    def __init__(self, history_len=8, model_path=None):
        self.calc = AngleCalculator()
        self.history = deque(maxlen=history_len)
        self.feature_buffer = deque(maxlen=24)
        self.window_size = 24
        self.model = None
        self.mean = None
        self.std = None
        self.class_names = list(LIVE_CLASSES)
        self.last_confidence = 0.0

        if model_path is None:
            base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
            model_path = os.path.join(base_dir, 'best_live_pose_cnn.pt')
        self._load_model(model_path)

    def _load_model(self, model_path):
        if not os.path.exists(model_path):
            return
        try:
            ckpt = torch.load(model_path, map_location='cpu', weights_only=False)
            n_feat = int(ckpt.get('n_features', 26))
            self.window_size = int(ckpt.get('window_size', 24))
            self.class_names = list(ckpt.get('class_names', LIVE_CLASSES))
            self.mean = np.array(ckpt['mean'], dtype=np.float32)
            self.std = np.array(ckpt['std'], dtype=np.float32)
            self.feature_buffer = deque(maxlen=self.window_size)
            model = Rehab1DCNN(input_size=n_feat, num_classes=len(self.class_names))
            model.load_state_dict(ckpt['model_state_dict'])
            model.eval()
            self.model = model
        except Exception:
            self.model = None

    def reset(self):
        self.history.clear()
        self.feature_buffer.clear()
        self.last_confidence = 0.0

    def _vis(self, pt):
        return pt.get('vis', pt.get('visibility', 1.0))

    def _predict_ml(self):
        if self.model is None or len(self.feature_buffer) < 10:
            return None, 0.0
        arr = np.array(self.feature_buffer, dtype=np.float32)
        if len(arr) < self.window_size:
            pad_n = self.window_size - len(arr)
            arr = np.pad(arr, ((pad_n, 0), (0, 0)), mode='edge')
        x = (arr[None, :, :] - self.mean) / self.std
        with torch.no_grad():
            logits = self.model(torch.from_numpy(x))
            probs = torch.softmax(logits, dim=1)[0].numpy()

        max_sh = float(np.max(arr[:, 0:2]) * 180.0)
        if max_sh < 46.0:
            for ex_block in ("Shoulder Abduction", "Shoulder Flexion", "Shoulder Scaption", "Wall Slide"):
                if ex_block in self.class_names:
                    probs[self.class_names.index(ex_block)] *= 0.05

        idx = int(np.argmax(probs))
        conf = float(probs[idx])
        return self.class_names[idx], conf

    def recognize_frame(self, lm):
        if not lm:
            return "Sabit / Beklemede"

        r_sh, l_sh = lm[12], lm[11]
        r_el, l_el = lm[14], lm[13]
        r_hip, l_hip = lm[24], lm[23]
        r_knee, l_knee = lm[26], lm[25]
        r_ankle, l_ankle = lm[28], lm[27]
        r_wr, l_wr = lm[16], lm[15]

        torso_h = self.calc.get_torso_height(lm)
        sh_dx = abs(r_sh['x'] - l_sh['x'])

        r_arm_vis = min(self._vis(r_sh), self._vis(r_el), self._vis(r_hip)) >= 0.45
        l_arm_vis = min(self._vis(l_sh), self._vis(l_el), self._vis(l_hip)) >= 0.45
        r_arm = self.calc.calculate_2d_angle(r_el, r_sh, r_hip) if r_arm_vis else 0.0
        l_arm = self.calc.calculate_2d_angle(l_el, l_sh, l_hip) if l_arm_vis else 0.0
        max_arm = max(r_arm, l_arm)

        r_leg_vis = min(self._vis(r_hip), self._vis(r_knee), self._vis(r_ankle)) >= 0.45
        l_leg_vis = min(self._vis(l_hip), self._vis(l_knee), self._vis(l_ankle)) >= 0.45
        r_knee_ang = self.calc.calculate_2d_angle(r_hip, r_knee, r_ankle) if r_leg_vis else 180.0
        l_knee_ang = self.calc.calculate_2d_angle(l_hip, l_knee, l_ankle) if l_leg_vis else 180.0
        min_knee = min(r_knee_ang, l_knee_ang)
        max_knee = max(r_knee_ang, l_knee_ang)
        knee_diff = abs(r_knee_ang - l_knee_ang) if (r_leg_vis and l_leg_vis) else 0.0

        r_hip_ang = self.calc.calculate_2d_angle(r_sh, r_hip, r_knee) if (self._vis(r_hip) >= 0.45 and self._vis(r_knee) >= 0.45) else 180.0
        l_hip_ang = self.calc.calculate_2d_angle(l_sh, l_hip, l_knee) if (self._vis(l_hip) >= 0.45 and self._vis(l_knee) >= 0.45) else 180.0
        min_hip = min(r_hip_ang, l_hip_ang)

        r_elbow_ang = self.calc.calculate_2d_angle(r_wr, r_el, r_sh) if (r_arm_vis and self._vis(r_wr) >= 0.45) else 180.0
        l_elbow_ang = self.calc.calculate_2d_angle(l_wr, l_el, l_sh) if (l_arm_vis and self._vis(l_wr) >= 0.45) else 180.0
        min_elbow = min(r_elbow_ang, l_elbow_ang)

        dy_ankle_norm = (abs(r_ankle['y'] - l_ankle['y']) / torso_h) if (r_leg_vis and l_leg_vis) else 0.0
        ankle_dx = abs(r_ankle['x'] - l_ankle['x']) if (r_leg_vis and l_leg_vis) else 0.0
        hip_dx = abs(r_hip['x'] - l_hip['x']) + 1e-4

        if r_leg_vis and l_leg_vis and sh_dx >= 0.075 and hip_dx >= 0.045 and ankle_dx > max(torso_h * 0.55, hip_dx * 1.85) and dy_ankle_norm < 0.22:
            if (min_knee < 155.0 or min_hip < 145.0) and (max_knee > 142.0 or knee_diff > 20.0):
                return "Side Lunge"

        if (r_leg_vis or l_leg_vis) and min_knee < 140.0:
            if r_leg_vis and l_leg_vis and sh_dx < 0.11 and ankle_dx > torso_h * 0.35:
                return "Forward Lunge"
            if r_leg_vis and l_leg_vis and knee_diff > 25.0:
                return "Forward Lunge"
            if min_knee < 135.0:
                return "Squat"

        if r_leg_vis and l_leg_vis and sh_dx >= 0.075 and min_knee > 148.0 and dy_ankle_norm < 0.35:
            r_hip_abd = self.calc.calculate_2d_angle(r_knee, r_hip, l_hip)
            l_hip_abd = self.calc.calculate_2d_angle(l_knee, l_hip, r_hip)
            if max(r_hip_abd, l_hip_abd) > 113.0:
                return "Standing Hip Abduction"

        if r_leg_vis and l_leg_vis and dy_ankle_norm > 0.25 and min_hip > 135.0:
            return "Single Leg Balance"

        if min_hip < 135.0 and (dy_ankle_norm > 0.14 or not (r_leg_vis and l_leg_vis)):
            return "Straight Leg Raise"

        if r_arm_vis and l_arm_vis and r_arm > 75.0 and l_arm > 75.0 and r_wr['y'] < r_sh['y'] and l_wr['y'] < l_sh['y'] and min_elbow < 135.0:
            return "Wall Slide"

        active_side = "r" if r_arm >= l_arm else "l"
        active_el_ang = r_elbow_ang if active_side == "r" else l_elbow_ang
        wr = r_wr if active_side == "r" else l_wr
        el = r_el if active_side == "r" else l_el
        sh = r_sh if active_side == "r" else l_sh

        if max_arm > 36.0 and active_el_ang > 130.0:
            is_side_view = (sh_dx < 0.13) or not (r_arm_vis and l_arm_vis)
            if is_side_view:
                face_dir = lm[0]['x'] - sh['x']
                arm_dir = wr['x'] - sh['x']
                if abs(face_dir) > 0.015:
                    dot = face_dir * arm_dir
                    if dot < -0.004:
                        return "Shoulder Extension"
                    if dot > 0.018 and max_arm > 50.0:
                        return "Shoulder Flexion"
                    return "Sabit / Beklemede"
            if max_arm > 50.0:
                dx = abs(wr['x'] - sh['x'])
                dz = abs(wr['z'] - sh['z'])
                if dx > dz * 0.85 or (max_arm > 125.0 and dx > torso_h * 0.18):
                    return "Shoulder Abduction"
                if r_arm_vis and l_arm_vis and r_arm > 50.0 and l_arm > 50.0 and abs(r_arm - l_arm) < 25.0 and dx > torso_h * 0.20:
                    return "Shoulder Scaption"
                return "Shoulder Flexion"

        if min_elbow < 105.0 and max_arm < 38.0:
            upper_arm = max(0.05, ((el['x'] - sh['x']) ** 2 + (el['y'] - sh['y']) ** 2) ** 0.5)
            if 65.0 <= active_el_ang <= 115.0 and (abs(wr['x'] - el['x']) / upper_arm) > 0.55 and sh_dx >= 0.08:
                return "Shoulder Rotation"
            return "Biceps Curl"

        return "Sabit / Beklemede"

    def recognize(self, lm):
        if not lm:
            return "Sabit / Beklemede"

        feats = extract_pose_features(lm, self.calc)
        self.feature_buffer.append(feats)

        if self.model is not None:
            ml_label, conf = self._predict_ml()
            if ml_label is None:
                return "Sabit / Beklemede"
            self.last_confidence = conf
            if conf >= 0.45:
                if ml_label == "Sabit / Beklemede":
                    return "Sabit / Beklemede"
                self.history.append(ml_label)
                return Counter(self.history).most_common(1)[0][0]
            return "Sabit / Beklemede"

        raw_label = self.recognize_frame(lm)
        if raw_label != "Sabit / Beklemede":
            self.history.append(raw_label)
        if not self.history:
            return raw_label
        if raw_label == "Sabit / Beklemede":
            return raw_label
        return Counter(self.history).most_common(1)[0][0]

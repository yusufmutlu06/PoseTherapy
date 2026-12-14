from collections import deque, Counter
from src.angle_calculator import AngleCalculator

class ExerciseRecognition:
    def __init__(self, history_len=8):
        self.calc = AngleCalculator()
        self.history = deque(maxlen=history_len)

    def reset(self):
        self.history.clear()

    def _vis(self, pt):
        return pt.get('vis', pt.get('visibility', 1.0))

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
        raw_label = self.recognize_frame(lm)
        if raw_label != "Sabit / Beklemede":
            self.history.append(raw_label)
        if not self.history:
            return raw_label
        if raw_label == "Sabit / Beklemede":
            return raw_label
        return Counter(self.history).most_common(1)[0][0]

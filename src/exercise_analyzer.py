from src.angle_calculator import AngleCalculator

class ExerciseAnalyzer:
    def __init__(self):
        self.calc = AngleCalculator()
        self._active_tri_side = None
        self._calf_base = None

    def reset(self):
        self.calc.reset()
        self._active_tri_side = None
        self._calf_base = None

    def _vis(self, pt):
        return pt.get('vis', pt.get('visibility', 1.0))

    def _pick_arm_side(self, lm, r_angle, l_angle, prefer_smaller=False):
        r_vis = min(self._vis(lm[12]), self._vis(lm[14]), self._vis(lm[16]))
        l_vis = min(self._vis(lm[11]), self._vis(lm[13]), self._vis(lm[15]))
        if r_vis >= 0.5 and l_vis < 0.45:
            return "right"
        if l_vis >= 0.5 and r_vis < 0.45:
            return "left"
        if prefer_smaller:
            return "right" if r_angle <= l_angle else "left"
        return "right" if r_angle >= l_angle else "left"

    def _pick_leg_side(self, lm, r_angle, l_angle, prefer_smaller=False):
        r_vis = min(self._vis(lm[24]), self._vis(lm[26]), self._vis(lm[28]))
        l_vis = min(self._vis(lm[23]), self._vis(lm[25]), self._vis(lm[27]))
        if r_vis >= 0.5 and l_vis < 0.45:
            return "right"
        if l_vis >= 0.5 and r_vis < 0.45:
            return "left"
        if prefer_smaller:
            return "right" if r_angle <= l_angle else "left"
        return "right" if r_angle >= l_angle else "left"

    def _is_upper_posture_valid(self, lm):
        r_leg_vis = min(self._vis(lm[24]), self._vis(lm[26]), self._vis(lm[28]))
        l_leg_vis = min(self._vis(lm[23]), self._vis(lm[25]), self._vis(lm[27]))
        if r_leg_vis >= 0.55:
            r_knee = self.calc.calculate_2d_angle(lm[24], lm[26], lm[28])
            if r_knee < 135.0:
                return False, "Ust vucut hareketi icin dizlerini bukme, dik dur"
        if l_leg_vis >= 0.55:
            l_knee = self.calc.calculate_2d_angle(lm[23], lm[25], lm[27])
            if l_knee < 135.0:
                return False, "Ust vucut hareketi icin dizlerini bukme, dik dur"
        return True, ""

    def analyze_shoulder_abduction(self, lm):
        r_angle = self.calc.smooth_angle("sh_abd_r", self.calc.calculate_2d_angle(lm[14], lm[12], lm[24]))
        l_angle = self.calc.smooth_angle("sh_abd_l", self.calc.calculate_2d_angle(lm[13], lm[11], lm[23]))
        active_side = self._pick_arm_side(lm, r_angle, l_angle)
        angle = r_angle if active_side == "right" else l_angle

        sh = lm[12] if active_side == "right" else lm[11]
        el = lm[14] if active_side == "right" else lm[13]
        wr = lm[16] if active_side == "right" else lm[15]

        compensations = []
        pose_valid, msg = self._is_upper_posture_valid(lm)
        if not pose_valid:
            compensations.append(msg)

        if self._vis(wr) < 0.45 or self._vis(el) < 0.45:
            pose_valid = False
            compensations.append("Kolu kamera alaninda net tut")

        if 45.0 < angle < 125.0:
            dx = abs(wr['x'] - sh['x'])
            dz = abs(wr['z'] - sh['z'])
            if dz > dx * 1.65 and abs(lm[12]['x'] - lm[11]['x']) > 0.10:
                pose_valid = False
                compensations.append("Kolu one degil tam yana dogru kaldir")

        form_penalty = 0.0
        tilt = self.calc.get_trunk_lateral_tilt(lm)
        if tilt > 12.0:
            compensations.append("Govdeni yana egme")
            form_penalty += min(22.0, (tilt - 12.0) * 1.8)
        sh_tilt_limit = 10.0 if angle < 120.0 else 15.0
        sh_tilt = self.calc.get_shoulder_level_tilt(lm)
        if abs(lm[12]['x'] - lm[11]['x']) > 0.10 and sh_tilt > sh_tilt_limit:
            compensations.append("Omuzunu yukari cekme")
            form_penalty += min(15.0, (sh_tilt - sh_tilt_limit) * 1.5)
        el_ang = self.calc.calculate_2d_angle(wr, el, sh)
        if el_ang < 145.0:
            compensations.append("Dirsegini duz tut")
            form_penalty += min(20.0, (145.0 - el_ang) * 0.8)

        return {
            'exercise': 'Shoulder Abduction',
            'angle': angle,
            'active_side': active_side,
            'target_met': angle >= 85.0 and pose_valid,
            'start_thresh': 35.0,
            'peak_thresh': 85.0,
            'ideal_peak': 95.0,
            'is_increasing': True,
            'pose_valid': pose_valid,
            'compensations': compensations,
            'form_penalty': round(form_penalty, 1)
        }

    def analyze_shoulder_flexion(self, lm):
        r_angle = self.calc.smooth_angle("sh_flex_r", self.calc.calculate_2d_angle(lm[14], lm[12], lm[24]))
        l_angle = self.calc.smooth_angle("sh_flex_l", self.calc.calculate_2d_angle(lm[13], lm[11], lm[23]))
        active_side = self._pick_arm_side(lm, r_angle, l_angle)
        angle = r_angle if active_side == "right" else l_angle

        sh = lm[12] if active_side == "right" else lm[11]
        el = lm[14] if active_side == "right" else lm[13]
        wr = lm[16] if active_side == "right" else lm[15]

        compensations = []
        pose_valid, msg = self._is_upper_posture_valid(lm)
        if not pose_valid:
            compensations.append(msg)

        if self._vis(wr) < 0.45 or self._vis(el) < 0.45:
            pose_valid = False
            compensations.append("Kolu kamera alaninda net tut")

        form_penalty = 0.0
        tilt = self.calc.get_trunk_lateral_tilt(lm)
        if tilt > 13.0:
            compensations.append("Govdeni geriye ya da yana egme")
            form_penalty += min(22.0, (tilt - 13.0) * 1.8)
        el_ang = self.calc.calculate_2d_angle(wr, el, sh)
        if el_ang < 145.0:
            compensations.append("Dirsegini kirma")
            form_penalty += min(20.0, (145.0 - el_ang) * 0.8)

        return {
            'exercise': 'Shoulder Flexion',
            'angle': angle,
            'active_side': active_side,
            'target_met': angle >= 85.0 and pose_valid,
            'start_thresh': 35.0,
            'peak_thresh': 85.0,
            'ideal_peak': 100.0,
            'is_increasing': True,
            'pose_valid': pose_valid,
            'compensations': compensations,
            'form_penalty': round(form_penalty, 1)
        }

    def analyze_shoulder_extension(self, lm):
        r_angle = self.calc.smooth_angle("sh_ext_r", self.calc.calculate_2d_angle(lm[14], lm[12], lm[24]))
        l_angle = self.calc.smooth_angle("sh_ext_l", self.calc.calculate_2d_angle(lm[13], lm[11], lm[23]))
        active_side = self._pick_arm_side(lm, r_angle, l_angle)
        angle = r_angle if active_side == "right" else l_angle

        sh = lm[12] if active_side == "right" else lm[11]
        el = lm[14] if active_side == "right" else lm[13]
        wr = lm[16] if active_side == "right" else lm[15]

        compensations = []
        pose_valid, msg = self._is_upper_posture_valid(lm)
        if not pose_valid:
            compensations.append(msg)

        if self._vis(wr) < 0.45 or self._vis(el) < 0.45:
            pose_valid = False
            compensations.append("Kolu kamera alaninda net tut")

        if angle > 35.0:
            face_dir = lm[0]['x'] - sh['x']
            arm_dir = wr['x'] - sh['x']
            if abs(face_dir) > 0.02 and (face_dir * arm_dir) > 0.01:
                pose_valid = False
                compensations.append("Kolu one degil arkaya dogru uzat")

        form_penalty = 0.0
        tilt = self.calc.get_trunk_lateral_tilt(lm)
        if tilt > 15.0:
            compensations.append("One dogru cok fazla egilme")
            form_penalty += min(22.0, (tilt - 15.0) * 1.8)

        el_ang = self.calc.calculate_2d_angle(wr, el, sh)
        if el_ang < 140.0:
            compensations.append("Dirsegini duz tut")
            form_penalty += min(20.0, (140.0 - el_ang) * 0.8)

        return {
            'exercise': 'Shoulder Extension',
            'angle': angle,
            'active_side': active_side,
            'target_met': angle >= 42.0 and pose_valid,
            'start_thresh': 22.0,
            'peak_thresh': 42.0,
            'ideal_peak': 50.0,
            'is_increasing': True,
            'pose_valid': pose_valid,
            'compensations': compensations,
            'form_penalty': round(form_penalty, 1)
        }

    def analyze_shoulder_rotation(self, lm):
        r_el = self.calc.calculate_2d_angle(lm[16], lm[14], lm[12])
        l_el = self.calc.calculate_2d_angle(lm[15], lm[13], lm[11])
        r_vis = min(self._vis(lm[14]), self._vis(lm[16]))
        l_vis = min(self._vis(lm[13]), self._vis(lm[15]))
        if r_vis >= 0.5 and l_vis < 0.45:
            active_side = "right"
        elif l_vis >= 0.5 and r_vis < 0.45:
            active_side = "left"
        else:
            active_side = "right" if abs(r_el - 90.0) < abs(l_el - 90.0) else "left"
        wr = lm[16] if active_side == "right" else lm[15]
        el = lm[14] if active_side == "right" else lm[13]
        sh = lm[12] if active_side == "right" else lm[11]
        upper_arm = max(0.05, ((el['x'] - sh['x']) ** 2 + (el['y'] - sh['y']) ** 2) ** 0.5)
        raw_rot = (abs(wr['x'] - el['x']) / upper_arm) * 100.0
        angle = self.calc.smooth_angle("sh_rot", raw_rot)
        compensations = []
        pose_valid, msg = self._is_upper_posture_valid(lm)
        if not pose_valid:
            compensations.append(msg)
        form_penalty = 0.0
        elbow_angle = r_el if active_side == "right" else l_el
        el_err = abs(elbow_angle - 90.0)
        if el_err > 45.0:
            compensations.append("Dirsegini 90 derecede sabit tut")
            form_penalty += min(22.0, (el_err - 45.0) * 0.7)
        return {
            'exercise': 'Shoulder Rotation',
            'angle': angle,
            'active_side': active_side,
            'target_met': angle >= 30.0 and pose_valid,
            'start_thresh': 12.0,
            'peak_thresh': 30.0,
            'ideal_peak': 48.0,
            'is_increasing': True,
            'pose_valid': pose_valid,
            'compensations': compensations,
            'form_penalty': round(form_penalty, 1)
        }

    def analyze_shoulder_scaption(self, lm):
        r_angle = self.calc.smooth_angle("sh_scap_r", self.calc.calculate_2d_angle(lm[14], lm[12], lm[24]))
        l_angle = self.calc.smooth_angle("sh_scap_l", self.calc.calculate_2d_angle(lm[13], lm[11], lm[23]))
        active_side = self._pick_arm_side(lm, r_angle, l_angle)
        angle = r_angle if active_side == "right" else l_angle

        sh = lm[12] if active_side == "right" else lm[11]
        el = lm[14] if active_side == "right" else lm[13]
        wr = lm[16] if active_side == "right" else lm[15]

        compensations = []
        pose_valid, msg = self._is_upper_posture_valid(lm)
        if not pose_valid:
            compensations.append(msg)

        if self._vis(wr) < 0.45 or self._vis(el) < 0.45:
            pose_valid = False
            compensations.append("Kolu kamera alaninda net tut")

        form_penalty = 0.0
        tilt = self.calc.get_trunk_lateral_tilt(lm)
        if tilt > 13.0:
            compensations.append("Govdeni yana egme")
            form_penalty += min(22.0, (tilt - 13.0) * 1.8)
        sh_tilt_limit = 11.0 if angle < 120.0 else 15.0
        sh_tilt = self.calc.get_shoulder_level_tilt(lm)
        if abs(lm[12]['x'] - lm[11]['x']) > 0.10 and sh_tilt > sh_tilt_limit:
            compensations.append("Omuzunu yukari cekme")
            form_penalty += min(15.0, (sh_tilt - sh_tilt_limit) * 1.5)
        el_ang = self.calc.calculate_2d_angle(wr, el, sh)
        if el_ang < 140.0:
            compensations.append("Dirsegini duz tut")
            form_penalty += min(20.0, (140.0 - el_ang) * 0.8)

        return {
            'exercise': 'Shoulder Scaption',
            'angle': angle,
            'active_side': active_side,
            'target_met': angle >= 85.0 and pose_valid,
            'start_thresh': 35.0,
            'peak_thresh': 85.0,
            'ideal_peak': 100.0,
            'is_increasing': True,
            'pose_valid': pose_valid,
            'compensations': compensations,
            'form_penalty': round(form_penalty, 1)
        }

    def analyze_wall_slide(self, lm):
        r_angle = self.calc.calculate_2d_angle(lm[14], lm[12], lm[24])
        l_angle = self.calc.calculate_2d_angle(lm[13], lm[11], lm[23])
        r_vis = min(self._vis(lm[12]), self._vis(lm[14]), self._vis(lm[24]))
        l_vis = min(self._vis(lm[11]), self._vis(lm[13]), self._vis(lm[23]))
        if r_vis >= 0.45 and l_vis < 0.45:
            raw_angle = r_angle
            both_vis = False
        elif l_vis >= 0.45 and r_vis < 0.45:
            raw_angle = l_angle
            both_vis = False
        else:
            raw_angle = (r_angle + l_angle) / 2.0
            both_vis = True
        avg_angle = self.calc.smooth_angle("wall_slide", raw_angle)
        compensations = []
        pose_valid, msg = self._is_upper_posture_valid(lm)
        if not pose_valid:
            compensations.append(msg)
        form_penalty = 0.0
        sym = self.calc.get_symmetry_difference(r_angle, l_angle)
        if both_vis and sym > 18.0:
            compensations.append("Iki kolunu esit yukseklikte kaydir")
            form_penalty += min(18.0, (sym - 18.0) * 0.9)
        tilt = self.calc.get_trunk_lateral_tilt(lm)
        if tilt > 12.0:
            compensations.append("Govdeni dik tut")
            form_penalty += min(20.0, (tilt - 12.0) * 1.8)
        return {
            'exercise': 'Wall Slide',
            'angle': avg_angle,
            'active_side': 'bilateral',
            'target_met': avg_angle >= 120.0 and pose_valid,
            'start_thresh': 80.0,
            'peak_thresh': 120.0,
            'ideal_peak': 145.0,
            'is_increasing': True,
            'pose_valid': pose_valid,
            'compensations': compensations,
            'form_penalty': round(form_penalty, 1)
        }

    def analyze_biceps_curl(self, lm):
        r_angle = self.calc.smooth_angle("curl_r", self.calc.calculate_2d_angle(lm[16], lm[14], lm[12]))
        l_angle = self.calc.smooth_angle("curl_l", self.calc.calculate_2d_angle(lm[15], lm[13], lm[11]))
        active_side = self._pick_arm_side(lm, r_angle, l_angle, prefer_smaller=True)
        angle = r_angle if active_side == "right" else l_angle
        sh_ang = self.calc.calculate_2d_angle(
            lm[14] if active_side == "right" else lm[13],
            lm[12] if active_side == "right" else lm[11],
            lm[24] if active_side == "right" else lm[23]
        )
        compensations = []
        pose_valid, msg = self._is_upper_posture_valid(lm)
        if not pose_valid:
            compensations.append(msg)
        form_penalty = 0.0
        if sh_ang > 45.0:
            pose_valid = False
            compensations.append("Ust kolunu govde yaninda sabit tut")
            form_penalty += min(24.0, (sh_ang - 45.0) * 1.0)
        tilt = self.calc.get_trunk_lateral_tilt(lm)
        if tilt > 12.0:
            compensations.append("Govdeni yana sallama")
            form_penalty += min(20.0, (tilt - 12.0) * 1.8)
        return {
            'exercise': 'Biceps Curl',
            'angle': angle,
            'active_side': active_side,
            'target_met': angle <= 48.0 and pose_valid,
            'start_thresh': 135.0,
            'peak_thresh': 48.0,
            'ideal_peak': 35.0,
            'is_increasing': False,
            'pose_valid': pose_valid,
            'compensations': compensations,
            'form_penalty': round(form_penalty, 1)
        }

    def analyze_triceps_extension(self, lm):
        r_angle = self.calc.smooth_angle("tri_r", self.calc.calculate_2d_angle(lm[16], lm[14], lm[12]))
        l_angle = self.calc.smooth_angle("tri_l", self.calc.calculate_2d_angle(lm[15], lm[13], lm[11]))
        r_vis = min(self._vis(lm[12]), self._vis(lm[14]), self._vis(lm[16]))
        l_vis = min(self._vis(lm[11]), self._vis(lm[13]), self._vis(lm[15]))
        if r_vis >= 0.5 and l_vis < 0.45:
            active_side = "right"
        elif l_vis >= 0.5 and r_vis < 0.45:
            active_side = "left"
        else:
            if r_angle < 130.0 and l_angle >= 140.0:
                self._active_tri_side = "right"
            elif l_angle < 130.0 and r_angle >= 140.0:
                self._active_tri_side = "left"
            elif self._active_tri_side is None:
                self._active_tri_side = "right" if r_angle <= l_angle else "left"
            active_side = self._active_tri_side
        angle = r_angle if active_side == "right" else l_angle
        compensations = []
        pose_valid, msg = self._is_upper_posture_valid(lm)
        if not pose_valid:
            compensations.append(msg)
        form_penalty = 0.0
        tilt = self.calc.get_trunk_lateral_tilt(lm)
        if tilt > 12.0:
            compensations.append("Govdeni dik tut")
            form_penalty += min(20.0, (tilt - 12.0) * 1.8)
        return {
            'exercise': 'Triceps Extension',
            'angle': angle,
            'active_side': active_side,
            'target_met': angle >= 150.0 and pose_valid,
            'start_thresh': 95.0,
            'peak_thresh': 150.0,
            'ideal_peak': 165.0,
            'is_increasing': True,
            'pose_valid': pose_valid,
            'compensations': compensations,
            'form_penalty': round(form_penalty, 1)
        }

    def analyze_squat(self, lm):
        r_knee = self.calc.smooth_angle("sq_r", self.calc.calculate_2d_angle(lm[24], lm[26], lm[28]))
        l_knee = self.calc.smooth_angle("sq_l", self.calc.calculate_2d_angle(lm[23], lm[25], lm[27]))
        r_vis = min(self._vis(lm[24]), self._vis(lm[26]), self._vis(lm[28]))
        l_vis = min(self._vis(lm[23]), self._vis(lm[25]), self._vis(lm[27]))
        if r_vis >= 0.5 and l_vis < 0.45:
            avg_knee = r_knee
        elif l_vis >= 0.5 and r_vis < 0.45:
            avg_knee = l_knee
        else:
            avg_knee = (r_knee + l_knee) / 2.0

        compensations = []
        pose_valid = max(r_vis, l_vis) >= 0.45
        if not pose_valid:
            compensations.append("Ayaklarin ve dizlerin kamerada gorunmeli")
        form_penalty = 0.0
        sym = self.calc.get_symmetry_difference(r_knee, l_knee)
        is_front_view = abs(lm[12]['x'] - lm[11]['x']) > 0.12
        if is_front_view and r_vis >= 0.5 and l_vis >= 0.5 and sym > 22.0:
            compensations.append("Iki dizine esit yuk ver")
            form_penalty += min(18.0, (sym - 22.0) * 0.8)
        tilt = self.calc.get_trunk_lateral_tilt(lm)
        if tilt > 18.0:
            compensations.append("Govdeni dik tut")
            form_penalty += min(20.0, (tilt - 18.0) * 1.4)
        return {
            'exercise': 'Squat',
            'angle': avg_knee,
            'active_side': 'bilateral',
            'target_met': avg_knee <= 115.0 and pose_valid,
            'start_thresh': 155.0,
            'peak_thresh': 115.0,
            'ideal_peak': 90.0,
            'is_increasing': False,
            'pose_valid': pose_valid,
            'compensations': compensations,
            'form_penalty': round(form_penalty, 1)
        }

    def analyze_forward_lunge(self, lm):
        r_knee = self.calc.smooth_angle("lunge_r", self.calc.calculate_2d_angle(lm[24], lm[26], lm[28]))
        l_knee = self.calc.smooth_angle("lunge_l", self.calc.calculate_2d_angle(lm[23], lm[25], lm[27]))
        active_side = self._pick_leg_side(lm, r_knee, l_knee, prefer_smaller=True)
        front_knee = r_knee if active_side == "right" else l_knee
        compensations = []
        pose_valid = max(self._vis(lm[28]), self._vis(lm[27])) >= 0.45
        if not pose_valid:
            compensations.append("Bacaklarin ve ayaklarin tamamen gorunmeli")
        form_penalty = 0.0
        tilt = self.calc.get_trunk_lateral_tilt(lm)
        if tilt > 20.0:
            compensations.append("Govdeni cok fazla egme, dik dur")
            form_penalty += min(22.0, (tilt - 20.0) * 1.8)
        return {
            'exercise': 'Forward Lunge',
            'angle': front_knee,
            'active_side': active_side,
            'target_met': front_knee <= 105.0 and pose_valid,
            'start_thresh': 136.0,
            'peak_thresh': 105.0,
            'ideal_peak': 88.0,
            'is_increasing': False,
            'pose_valid': pose_valid,
            'compensations': compensations,
            'form_penalty': round(form_penalty, 1)
        }

    def analyze_side_lunge(self, lm):
        r_knee = self.calc.smooth_angle("sl_r", self.calc.calculate_2d_angle(lm[24], lm[26], lm[28]))
        l_knee = self.calc.smooth_angle("sl_l", self.calc.calculate_2d_angle(lm[23], lm[25], lm[27]))
        active_side = self._pick_leg_side(lm, r_knee, l_knee, prefer_smaller=True)
        bent_knee = r_knee if active_side == "right" else l_knee
        straight_knee = l_knee if active_side == "right" else r_knee
        compensations = []
        pose_valid = max(self._vis(lm[28]), self._vis(lm[27])) >= 0.45
        if not pose_valid:
            compensations.append("Bacaklarin ve ayaklarin tamamen gorunmeli")
        form_penalty = 0.0
        if straight_knee < 140.0:
            compensations.append("Diger bacagini duz tut")
            form_penalty += min(20.0, (140.0 - straight_knee) * 0.8)
        tilt = self.calc.get_trunk_lateral_tilt(lm)
        if tilt > 22.0:
            compensations.append("Govdeni merkezde dik tut")
            form_penalty += min(20.0, (tilt - 22.0) * 1.8)
        return {
            'exercise': 'Side Lunge',
            'angle': bent_knee,
            'active_side': active_side,
            'target_met': bent_knee <= 120.0 and pose_valid,
            'start_thresh': 152.0,
            'peak_thresh': 120.0,
            'ideal_peak': 100.0,
            'is_increasing': False,
            'pose_valid': pose_valid,
            'compensations': compensations,
            'form_penalty': round(form_penalty, 1)
        }

    def analyze_single_leg_balance(self, lm):
        r_ankle_y = lm[28]['y']
        l_ankle_y = lm[27]['y']
        torso_h = self.calc.get_torso_height(lm)
        dy = (abs(r_ankle_y - l_ankle_y) / torso_h) * 100.0
        angle = self.calc.smooth_angle("balance_dy", dy)
        compensations = []
        pose_valid = max(self._vis(lm[28]), self._vis(lm[27])) >= 0.35 and min(self._vis(lm[28]), self._vis(lm[27])) >= 0.25
        if not pose_valid:
            compensations.append("Ayaklarin tamamen gorunmeli")
        form_penalty = 0.0
        tilt = self.calc.get_trunk_lateral_tilt(lm)
        if tilt > 15.0:
            compensations.append("Dengeni koru, govdeni egme")
            form_penalty += min(22.0, (tilt - 15.0) * 1.8)
        return {
            'exercise': 'Single Leg Balance',
            'angle': angle,
            'active_side': 'right' if r_ankle_y < l_ankle_y else 'left',
            'target_met': angle >= 20.0 and pose_valid,
            'start_thresh': 7.0,
            'peak_thresh': 20.0,
            'ideal_peak': 32.0,
            'is_increasing': True,
            'pose_valid': pose_valid,
            'compensations': compensations,
            'form_penalty': round(form_penalty, 1)
        }

    def analyze_standing_hip_abduction(self, lm):
        r_ang = self.calc.smooth_angle("hip_abd_r", self.calc.calculate_2d_angle(lm[26], lm[24], lm[23]))
        l_ang = self.calc.smooth_angle("hip_abd_l", self.calc.calculate_2d_angle(lm[25], lm[23], lm[24]))
        active_side = self._pick_leg_side(lm, r_ang, l_ang)
        angle = r_ang if active_side == "right" else l_ang
        knee_ang = self.calc.calculate_2d_angle(
            lm[24] if active_side == "right" else lm[23],
            lm[26] if active_side == "right" else lm[25],
            lm[28] if active_side == "right" else lm[27]
        )
        compensations = []
        pose_valid = min(self._vis(lm[24]), self._vis(lm[23])) >= 0.45 and max(self._vis(lm[26]), self._vis(lm[25])) >= 0.45
        if not pose_valid:
            compensations.append("Kalcan ve bacaklarin kamerada gorunmeli")
        form_penalty = 0.0
        if knee_ang < 145.0:
            compensations.append("Dizini bukmeden bacagi yana ac")
            form_penalty += min(20.0, (145.0 - knee_ang) * 0.8)
        tilt = self.calc.get_trunk_lateral_tilt(lm)
        if tilt > 13.0:
            compensations.append("Govdeni yana kaydirma")
            form_penalty += min(20.0, (tilt - 13.0) * 1.8)
        return {
            'exercise': 'Standing Hip Abduction',
            'angle': angle,
            'active_side': active_side,
            'target_met': angle >= 115.0 and pose_valid,
            'start_thresh': 98.0,
            'peak_thresh': 115.0,
            'ideal_peak': 126.0,
            'is_increasing': True,
            'pose_valid': pose_valid,
            'compensations': compensations,
            'form_penalty': round(form_penalty, 1)
        }

    def analyze_straight_leg_raise(self, lm):
        r_hip_ang = self.calc.smooth_angle("slr_r", self.calc.calculate_2d_angle(lm[12], lm[24], lm[26]))
        l_hip_ang = self.calc.smooth_angle("slr_l", self.calc.calculate_2d_angle(lm[11], lm[23], lm[25]))
        active_side = self._pick_leg_side(lm, r_hip_ang, l_hip_ang, prefer_smaller=True)
        angle = r_hip_ang if active_side == "right" else l_hip_ang
        compensations = []
        r_vis = min(self._vis(lm[24]), self._vis(lm[26]), self._vis(lm[28]))
        l_vis = min(self._vis(lm[23]), self._vis(lm[25]), self._vis(lm[27]))
        pose_valid = max(r_vis, l_vis) >= 0.45
        if not pose_valid:
            compensations.append("Bacagin tamamen gorunmeli")
        form_penalty = 0.0
        knee_ang = self.calc.calculate_2d_angle(lm[24], lm[26], lm[28]) if active_side == "right" else self.calc.calculate_2d_angle(lm[23], lm[25], lm[27])
        if knee_ang < 145.0:
            pose_valid = False
            compensations.append("Dizini bukmeden duz kaldir")
            form_penalty += min(24.0, (145.0 - knee_ang) * 0.8)
        tilt = self.calc.get_trunk_lateral_tilt(lm)
        is_lying = tilt > 55.0
        if not is_lying and tilt > 15.0:
            compensations.append("Govdeni dik tut")
            form_penalty += min(20.0, (tilt - 15.0) * 1.8)
        return {
            'exercise': 'Straight Leg Raise',
            'angle': angle,
            'active_side': active_side,
            'target_met': angle <= 120.0 and pose_valid,
            'start_thresh': 158.0,
            'peak_thresh': 120.0,
            'ideal_peak': 102.0,
            'is_increasing': False,
            'pose_valid': pose_valid,
            'compensations': compensations,
            'form_penalty': round(form_penalty, 1)
        }

    def analyze_calf_raise(self, lm):
        r_heel, l_heel = lm[30], lm[29]
        r_toe, l_toe = lm[32], lm[31]
        torso_h = self.calc.get_torso_height(lm)
        r_lift = max(0.0, (r_toe['y'] - r_heel['y']) / torso_h) * 100.0
        l_lift = max(0.0, (l_toe['y'] - l_heel['y']) / torso_h) * 100.0
        raw_rise = (r_lift + l_lift) / 2.0
        rise = self.calc.smooth_angle("calf_rise", raw_rise)
        compensations = []
        pose_valid = max(
            min(self._vis(r_heel), self._vis(r_toe)),
            min(self._vis(l_heel), self._vis(l_toe))
        ) >= 0.40
        if not pose_valid:
            compensations.append("Ayak parmak uclarin ve topuklarin gorunmeli")
        form_penalty = 0.0
        tilt = self.calc.get_trunk_lateral_tilt(lm)
        if tilt > 14.0:
            compensations.append("Govdeni dik tut")
            form_penalty += min(18.0, (tilt - 14.0) * 1.6)
        return {
            'exercise': 'Calf Raise',
            'angle': rise,
            'active_side': 'bilateral',
            'target_met': rise >= 9.2 and pose_valid,
            'start_thresh': 6.5,
            'peak_thresh': 9.2,
            'ideal_peak': 12.0,
            'is_increasing': True,
            'pose_valid': pose_valid,
            'compensations': compensations,
            'form_penalty': round(form_penalty, 1)
        }

    def analyze_sit_to_stand(self, lm):
        r_knee = self.calc.smooth_angle("sts_r", self.calc.calculate_2d_angle(lm[24], lm[26], lm[28]))
        l_knee = self.calc.smooth_angle("sts_l", self.calc.calculate_2d_angle(lm[23], lm[25], lm[27]))
        r_vis = min(self._vis(lm[24]), self._vis(lm[26]), self._vis(lm[28]))
        l_vis = min(self._vis(lm[23]), self._vis(lm[25]), self._vis(lm[27]))
        if r_vis >= 0.5 and l_vis < 0.45:
            avg_knee = r_knee
        elif l_vis >= 0.5 and r_vis < 0.45:
            avg_knee = l_knee
        else:
            avg_knee = (r_knee + l_knee) / 2.0
        compensations = []
        pose_valid = max(r_vis, l_vis) >= 0.45
        if not pose_valid:
            compensations.append("Ayaklarin ve dizlerin kamerada gorunmeli")
        form_penalty = 0.0
        tilt = self.calc.get_trunk_lateral_tilt(lm)
        if tilt > 28.0:
            compensations.append("Govdeni cok fazla egme")
            form_penalty += min(18.0, (tilt - 28.0) * 1.4)
        return {
            'exercise': 'Sit to Stand',
            'angle': avg_knee,
            'active_side': 'bilateral',
            'target_met': avg_knee <= 112.0 and pose_valid,
            'start_thresh': 150.0,
            'peak_thresh': 112.0,
            'ideal_peak': 95.0,
            'is_increasing': False,
            'pose_valid': pose_valid,
            'compensations': compensations,
            'form_penalty': round(form_penalty, 1)
        }

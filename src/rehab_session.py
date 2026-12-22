import time
from collections import deque, Counter
from src.pose_estimator import PoseEstimator
from src.exercise_recognition import ExerciseRecognition
from src.exercise_analyzer import ExerciseAnalyzer
from src.feedback_engine import FeedbackEngine
from src.scoring_engine import ScoringEngine
from src.visual_guide import draw_correction_overlay, EXERCISE_GUIDES

class RehabSession:
    def __init__(self):
        self.estimator = PoseEstimator()
        self.recognizer = ExerciseRecognition()
        self.analyzer = ExerciseAnalyzer()
        self.feedback_engine = FeedbackEngine()
        self.scoring_engine = ScoringEngine()

        self.method_map = {
            "Shoulder Abduction": self.analyzer.analyze_shoulder_abduction,
            "Shoulder Flexion": self.analyzer.analyze_shoulder_flexion,
            "Shoulder Extension": self.analyzer.analyze_shoulder_extension,
            "Shoulder Rotation": self.analyzer.analyze_shoulder_rotation,
            "Shoulder Scaption": self.analyzer.analyze_shoulder_scaption,
            "Wall Slide": self.analyzer.analyze_wall_slide,
            "Biceps Curl": self.analyzer.analyze_biceps_curl,
            "Triceps Extension": self.analyzer.analyze_triceps_extension,
            "Squat": self.analyzer.analyze_squat,
            "Forward Lunge": self.analyzer.analyze_forward_lunge,
            "Side Lunge": self.analyzer.analyze_side_lunge,
            "Single Leg Balance": self.analyzer.analyze_single_leg_balance,
            "Standing Hip Abduction": self.analyzer.analyze_standing_hip_abduction,
            "Straight Leg Raise": self.analyzer.analyze_straight_leg_raise,
            "Calf Raise": self.analyzer.analyze_calf_raise,
            "Sit to Stand": self.analyzer.analyze_sit_to_stand
        }

        self.upper_exercises = {
            "Shoulder Abduction", "Shoulder Flexion", "Shoulder Extension",
            "Shoulder Rotation", "Shoulder Scaption", "Wall Slide",
            "Biceps Curl", "Triceps Extension"
        }

        self.mode = "auto"
        self.selected_exercise = "Shoulder Abduction"
        self.active_exercise = "Sabit / Beklemede"
        self.prev_exercise = "Sabit / Beklemede"

        self.state = "START"
        self.rep_count = 0
        self.session_time = 0.0
        self._last_wall_time = None
        self.rep_start_time = 0.0

        self.last_rep_score = 0
        self.last_deductions = []
        self.rep_history = []
        self.angle_history = deque(maxlen=100)
        self.mistake_counts = Counter()
        self.last_analysis = None

        self.reset_rep_tracker()

        self.current_status = {
            "mode": self.mode,
            "selected_exercise": self.selected_exercise,
            "active_exercise": self.active_exercise,
            "tr_name": "Hareket Bekleniyor",
            "state": "START",
            "angle": 0.0,
            "start_thresh": 0.0,
            "peak_thresh": 90.0,
            "is_increasing": True,
            "target_met": False,
            "rep_count": 0,
            "last_score": 0,
            "last_deductions": [],
            "feedback": "Kameraya gorunur sekilde pozisyon alin",
            "compensations": [],
            "is_visible": False,
            "pose_valid": True,
            "quality_score": 0,
            "quality_label": "Yetersiz Goruntu",
            "guide": None,
            "angle_history": []
        }

    def _vis(self, lm, idx):
        return lm[idx].get('vis', lm[idx].get('visibility', 0.0))

    def check_smart_visibility(self, lm):
        if not lm:
            return False, "Kamerada kisi algilanamadi"

        r_upper = min(self._vis(lm, 12), self._vis(lm, 14), self._vis(lm, 24)) >= 0.45
        l_upper = min(self._vis(lm, 11), self._vis(lm, 13), self._vis(lm, 23)) >= 0.45
        r_leg = min(self._vis(lm, 24), self._vis(lm, 26), self._vis(lm, 28)) >= 0.45
        l_leg = min(self._vis(lm, 23), self._vis(lm, 25), self._vis(lm, 27)) >= 0.45

        ex = self.selected_exercise if self.mode == "manual" else self.active_exercise
        if ex in self.upper_exercises:
            if r_upper or l_upper:
                return True, ""
            return False, "Omuz, dirsek ve kalcaniz kamerada gorunmeli"
        elif ex in self.method_map:
            if r_leg or l_leg:
                return True, ""
            return False, "Kalca, diz ve ayak bilekleriniz kamerada gorunmeli"
        else:
            if r_upper or l_upper or r_leg or l_leg:
                return True, ""
            return False, "Vucudunuz kamerada net gorunmeli"

    def set_mode(self, mode, exercise_name=None):
        self.mode = mode
        if exercise_name and exercise_name in self.method_map:
            self.selected_exercise = exercise_name
        self.state = "START"
        self.rep_start_time = self.session_time
        self.recognizer.reset()
        self.analyzer.reset()
        self.scoring_engine.reset_live()
        self.reset_rep_tracker()
        if mode == "manual":
            self.active_exercise = self.selected_exercise
            self.prev_exercise = self.selected_exercise
        else:
            self.active_exercise = "Sabit / Beklemede"
            self.prev_exercise = "Sabit / Beklemede"

    def reset_rep_tracker(self):
        self.rep_target_met = False
        self.rep_compensations = set()
        self.peak_enter_time = None
        self.held_at_peak = False
        self.rep_best_angle = None
        self.rep_total_frames = 0
        self.rep_comp_frames = 0
        self.rep_mismatch_frames = 0
        self.rep_prev_angle = None
        self.rep_prev_dir = 0
        self.rep_jitter_count = 0

    def reset_session(self):
        self.state = "START"
        self.rep_count = 0
        self.session_time = 0.0
        self._last_wall_time = None
        self.rep_start_time = 0.0
        self.recognizer.reset()
        self.analyzer.reset()
        self.scoring_engine.reset_live()
        self.reset_rep_tracker()
        self.last_rep_score = 0
        self.last_deductions = []
        self.rep_history = []
        self.angle_history.clear()
        self.mistake_counts.clear()
        self.last_analysis = None
        if self.mode == "manual":
            self.active_exercise = self.selected_exercise
            self.prev_exercise = self.selected_exercise
            guide = EXERCISE_GUIDES.get(self.active_exercise)
            tr_name = guide["tr_name"] if guide else self.active_exercise
        else:
            self.active_exercise = "Sabit / Beklemede"
            self.prev_exercise = "Sabit / Beklemede"
            guide = None
            tr_name = "Hareket Bekleniyor"
        self.current_status.update({
            "active_exercise": self.active_exercise,
            "tr_name": tr_name,
            "state": "START",
            "angle": 0.0,
            "rep_count": 0,
            "last_score": 0,
            "last_deductions": [],
            "compensations": [],
            "guide": guide,
            "angle_history": []
        })

    def _update_state(self, current_angle, start_thresh, peak_thresh, is_increasing):
        completed = False
        span = max(1.0, abs(peak_thresh - start_thresh))
        start_margin = max(0.4, min(4.0, span * 0.08))
        peak_margin = max(0.6, min(6.0, span * 0.14))
        return_margin = max(0.5, min(6.0, span * 0.16))

        if is_increasing:
            if self.state == "START":
                if current_angle > start_thresh + start_margin:
                    self.state = "MOVING"
                    self.rep_start_time = self.session_time
            elif self.state == "MOVING":
                if current_angle >= peak_thresh:
                    self.state = "PEAK"
                elif current_angle <= start_thresh:
                    self.state = "START"
                    self.reset_rep_tracker()
            elif self.state == "PEAK":
                if current_angle < peak_thresh - peak_margin:
                    self.state = "RETURN"
            elif self.state == "RETURN":
                if current_angle <= start_thresh + return_margin:
                    self.state = "START"
                    if (self.session_time - self.rep_start_time) >= 0.45 and self.rep_total_frames >= 6:
                        self.rep_count += 1
                        completed = True
                    else:
                        self.reset_rep_tracker()
                elif current_angle >= peak_thresh:
                    self.state = "PEAK"
        else:
            if self.state == "START":
                if current_angle < start_thresh - start_margin:
                    self.state = "MOVING"
                    self.rep_start_time = self.session_time
            elif self.state == "MOVING":
                if current_angle <= peak_thresh:
                    self.state = "PEAK"
                elif current_angle >= start_thresh:
                    self.state = "START"
                    self.reset_rep_tracker()
            elif self.state == "PEAK":
                if current_angle > peak_thresh + peak_margin:
                    self.state = "RETURN"
            elif self.state == "RETURN":
                if current_angle >= start_thresh - return_margin:
                    self.state = "START"
                    if (self.session_time - self.rep_start_time) >= 0.45 and self.rep_total_frames >= 6:
                        self.rep_count += 1
                        completed = True
                    else:
                        self.reset_rep_tracker()
                elif current_angle <= peak_thresh:
                    self.state = "PEAK"

        return self.state, completed

    def _record_completed_rep(self, analysis, current_angle, count_inc=False):
        rep_dur = max(0.3, self.session_time - self.rep_start_time)
        total_f = max(1, self.rep_total_frames)
        comp_ratio = self.rep_comp_frames / total_f
        mismatch_ratio = self.rep_mismatch_frames / total_f

        if rep_dur < 0.70:
            mismatch_ratio = 1.0

        start_th = analysis['start_thresh']
        ideal_pk = analysis.get('ideal_peak', analysis['peak_thresh'])
        best_ang = self.rep_best_angle if self.rep_best_angle is not None else current_angle
        span = abs(ideal_pk - start_th)
        if span > 1e-3:
            achieved = (best_ang - start_th) if analysis['is_increasing'] else (start_th - best_ang)
            rom_ratio = max(0.0, min(1.0, achieved / span))
        else:
            rom_ratio = 1.0

        comps_list = list(self.rep_compensations)
        self.last_rep_score, self.last_deductions = self.scoring_engine.calculate_rep_score(
            target_met=self.rep_target_met,
            compensations=comps_list,
            rep_duration=rep_dur,
            held_at_peak=self.held_at_peak,
            rom_ratio=rom_ratio,
            comp_ratio=comp_ratio,
            jitter_count=max(0, self.rep_jitter_count - 1),
            pose_mismatch_ratio=mismatch_ratio
        )

        for comp in comps_list:
            self.mistake_counts[comp] += 1

        if count_inc:
            self.rep_count += 1

        guide_info = EXERCISE_GUIDES.get(self.active_exercise, {})
        self.rep_history.append({
            "rep": self.rep_count,
            "exercise": guide_info.get("tr_name", self.active_exercise),
            "duration": round(rep_dur, 2),
            "score": self.last_rep_score,
            "deductions": list(self.last_deductions),
            "mistakes": comps_list
        })
        self.reset_rep_tracker()

    def finalize_partial_rep(self):
        rep_dur = self.session_time - self.rep_start_time
        if (
            self.last_analysis is not None
            and self.state in ("PEAK", "RETURN")
            and self.rep_target_met
            and self.rep_total_frames >= 10
            and rep_dur >= 0.90
        ):
            self._record_completed_rep(self.last_analysis, self.rep_best_angle or 0.0, count_inc=True)
            self.state = "START"
            self.reset_rep_tracker()

    def process_frame(self, frame, frame_dt=None):
        if frame_dt is not None:
            self.session_time += max(0.005, float(frame_dt))
        else:
            now = time.time()
            if self._last_wall_time is not None:
                self.session_time += min(0.2, max(0.0, now - self._last_wall_time))
            self._last_wall_time = now

        results = self.estimator.process(frame)
        self.estimator.draw(frame, results)
        landmarks = self.estimator.get_landmarks(results)
        is_visible, vis_msg = self.check_smart_visibility(landmarks)

        current_angle = 0.0
        state = self.state
        feedback = vis_msg
        analysis = None
        completed_rep = False
        pose_valid = True

        if landmarks and is_visible:
            if self.mode == "auto":
                detected_ex = self.recognizer.recognize(landmarks)
                if detected_ex != "Sabit / Beklemede":
                    if self.state == "START" or self.active_exercise == "Sabit / Beklemede":
                        self.active_exercise = detected_ex
                    elif detected_ex != self.active_exercise:
                        if self.state == "MOVING" or self.recognizer.history.count(detected_ex) >= 5:
                            self.active_exercise = detected_ex
            else:
                self.active_exercise = self.selected_exercise

            if self.active_exercise != self.prev_exercise:
                self.state = "START"
                self.analyzer.reset()
                self.scoring_engine.reset_live()
                self.reset_rep_tracker()
                self.prev_exercise = self.active_exercise

            analyze_fn = self.method_map.get(self.active_exercise)
            if analyze_fn:
                analysis = analyze_fn(landmarks)
                self.last_analysis = analysis
                current_angle = float(analysis['angle'])
                pose_valid = analysis.get('pose_valid', True)

                state, completed_rep = self._update_state(
                    current_angle=current_angle,
                    start_thresh=analysis['start_thresh'],
                    peak_thresh=analysis['peak_thresh'],
                    is_increasing=analysis['is_increasing']
                )

                if state in ("MOVING", "PEAK", "RETURN"):
                    self.rep_total_frames += 1
                    if not pose_valid:
                        self.rep_mismatch_frames += 1
                    if analysis['target_met']:
                        self.rep_target_met = True
                    if analysis['compensations']:
                        self.rep_comp_frames += 1
                        for comp in analysis['compensations']:
                            self.rep_compensations.add(comp)

                    if self.rep_best_angle is None:
                        self.rep_best_angle = current_angle
                    elif analysis['is_increasing']:
                        self.rep_best_angle = max(self.rep_best_angle, current_angle)
                    else:
                        self.rep_best_angle = min(self.rep_best_angle, current_angle)

                    if self.rep_prev_angle is not None:
                        diff = current_angle - self.rep_prev_angle
                        if abs(diff) > 3.5:
                            cur_dir = 1 if diff > 0 else -1
                            if self.rep_prev_dir != 0 and cur_dir != self.rep_prev_dir:
                                self.rep_jitter_count += 1
                            self.rep_prev_dir = cur_dir
                    self.rep_prev_angle = current_angle

                if state == "PEAK":
                    if self.peak_enter_time is None:
                        self.peak_enter_time = self.session_time
                    elif (self.session_time - self.peak_enter_time) >= 0.25:
                        self.held_at_peak = True
                else:
                    self.peak_enter_time = None

                if completed_rep:
                    self._record_completed_rep(analysis, current_angle, count_inc=False)

                feedback = self.feedback_engine.generate_feedback(
                    analysis, state, completed_rep, is_visible, vis_msg
                )
                draw_correction_overlay(frame, landmarks, self.active_exercise, analysis)
                self.angle_history.append(round(current_angle, 1))
            else:
                feedback = "Harekete baslayin veya yukaridan egzersiz secin"

        q_score, q_label = self.scoring_engine.get_live_quality_indicator(
            analysis['compensations'] if analysis else [],
            is_visible,
            pose_valid,
            analysis=analysis,
            state=state
        )

        guide = EXERCISE_GUIDES.get(self.active_exercise)
        self.current_status = {
            "mode": self.mode,
            "selected_exercise": self.selected_exercise,
            "active_exercise": self.active_exercise,
            "tr_name": guide["tr_name"] if guide else self.active_exercise,
            "state": state,
            "angle": round(current_angle, 1),
            "start_thresh": analysis['start_thresh'] if analysis else 0.0,
            "peak_thresh": analysis['peak_thresh'] if analysis else 90.0,
            "is_increasing": analysis['is_increasing'] if analysis else True,
            "target_met": analysis['target_met'] if analysis else False,
            "rep_count": self.rep_count,
            "last_score": self.last_rep_score,
            "last_deductions": list(self.last_deductions),
            "feedback": feedback,
            "compensations": analysis['compensations'] if analysis else [],
            "is_visible": is_visible,
            "pose_valid": pose_valid,
            "quality_score": q_score,
            "quality_label": q_label,
            "guide": guide,
            "angle_history": list(self.angle_history)
        }
        return frame, self.current_status

    def get_session_summary(self):
        total_reps = len(self.rep_history)
        avg_score = round(sum(r['score'] for r in self.rep_history) / total_reps, 1) if total_reps > 0 else 0
        top_mistakes = [{"mistake": k, "count": v} for k, v in self.mistake_counts.most_common(5)]
        return {
            "total_reps": total_reps,
            "avg_score": avg_score,
            "top_mistakes": top_mistakes,
            "rep_history": list(reversed(self.rep_history)),
            "angle_history": list(self.angle_history)
        }

    def close(self):
        self.estimator.close()

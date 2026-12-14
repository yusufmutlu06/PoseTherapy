import cv2
import numpy as np
import mediapipe as mp

class PoseEstimator:
    def __init__(self, min_detection_confidence=0.5, min_tracking_confidence=0.5):
        self.mp_pose = mp.solutions.pose
        self.mp_drawing = mp.solutions.drawing_utils
        self.pose = self.mp_pose.Pose(
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
            model_complexity=1
        )

    def process(self, frame):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.pose.process(rgb)
        return results

    def get_landmarks(self, results):
        if not results or not results.pose_landmarks:
            return None
        lm = results.pose_landmarks.landmark
        data = {}
        for idx, point in enumerate(lm):
            data[idx] = {
                'x': point.x,
                'y': point.y,
                'z': point.z,
                'vis': point.visibility
            }
        return data

    def check_visibility(self, landmarks, required_indices, min_vis=0.5):
        if not landmarks:
            return False, "Kullanici gorunmuyor"
        for idx in required_indices:
            if idx not in landmarks or landmarks[idx]['vis'] < min_vis:
                return False, "Vucudunuzun tamami kamerada gorunmeli"
        return True, "Gorunurluk uygun"

    def draw(self, frame, results):
        if results and results.pose_landmarks:
            self.mp_drawing.draw_landmarks(
                frame,
                results.pose_landmarks,
                self.mp_pose.POSE_CONNECTIONS
            )

    def close(self):
        self.pose.close()

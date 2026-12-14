import time

class ExerciseStateMachine:
    def __init__(self, min_hold_time=0.25, min_rep_duration=0.45):
        self.state = "START"
        self.min_hold_time = min_hold_time
        self.min_rep_duration = min_rep_duration
        self.rep_count = 0
        self.state_enter_time = time.time()
        self.peak_enter_time = 0.0
        self.rep_start_time = 0.0

    def reset(self):
        self.state = "START"
        self.rep_count = 0
        self.state_enter_time = time.time()

    def update(self, current_angle, start_thresh, peak_thresh, is_increasing=True, now=None):
        now = time.time() if now is None else now
        completed_rep = False
        span = max(1.0, abs(peak_thresh - start_thresh))
        start_margin = max(0.4, min(4.0, span * 0.08))
        peak_margin = max(0.6, min(6.0, span * 0.14))
        return_margin = max(0.5, min(6.0, span * 0.16))

        if is_increasing:
            at_start = current_angle <= start_thresh + return_margin
            at_peak = current_angle >= peak_thresh
            moving_forward = current_angle > start_thresh + start_margin
            moving_back = current_angle < peak_thresh - peak_margin
        else:
            at_start = current_angle >= start_thresh - return_margin
            at_peak = current_angle <= peak_thresh
            moving_forward = current_angle < start_thresh - start_margin
            moving_back = current_angle > peak_thresh + peak_margin

        if self.state == "START":
            if moving_forward:
                self.state = "MOVING"
                self.rep_start_time = now
                self.state_enter_time = now

        elif self.state == "MOVING":
            if at_peak:
                self.state = "PEAK"
                self.peak_enter_time = now
                self.state_enter_time = now
            elif (current_angle <= start_thresh if is_increasing else current_angle >= start_thresh):
                self.state = "START"

        elif self.state == "PEAK":
            if moving_back:
                self.state = "RETURN"
                self.state_enter_time = now

        elif self.state == "RETURN":
            if at_start:
                duration = now - self.rep_start_time
                if duration >= self.min_rep_duration:
                    self.rep_count += 1
                    completed_rep = True
                self.state = "START"
                self.state_enter_time = now
            elif at_peak:
                self.state = "PEAK"

        return self.state, completed_rep

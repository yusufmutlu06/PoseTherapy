class FeedbackEngine:
    def __init__(self):
        self.last_feedback = "Pozisyon alin"

    def generate_feedback(self, analysis_result, state, completed_rep, is_visible, vis_msg):
        if not is_visible:
            return vis_msg

        comps = analysis_result.get('compensations', [])
        if comps:
            return comps[0]

        if completed_rep:
            return "Mukemmel tekrar!"

        if state == "START":
            return "Hareketi baslatin"
        elif state == "MOVING":
            return "Hedef aciya dogru devam edin"
        elif state == "PEAK":
            return "Guzel, tepe noktada biraz bekleyin"
        elif state == "RETURN":
            return "Kontrollu sekilde baslangica donun"

        return "Devam edin"

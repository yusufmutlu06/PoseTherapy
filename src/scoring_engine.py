class ScoringEngine:
    def __init__(self):
        self.last_score = 0
        self.deductions = []

    def calculate_rep_score(
        self,
        target_met,
        compensations,
        rep_duration,
        held_at_peak=False,
        rom_ratio=1.0,
        comp_ratio=0.0,
        jitter_count=0,
        pose_mismatch_ratio=0.0
    ):
        reasons = []

        if pose_mismatch_ratio > 0.35:
            reasons.append("Secilen hareketle uyusmayan durus / sallamasyon (-60)")
            rom_score = 10
            form_score = 10
            tempo_score = 5
            score = rom_score + form_score + tempo_score
            self.last_score = score
            self.deductions = reasons
            return score, reasons

        rom_clamped = max(0.0, min(1.0, rom_ratio))
        if not target_met:
            rom_score = int(round(rom_clamped * 20))
            reasons.append(f"Hedef eklem acisina tam ulasilmadi (-{40 - rom_score})")
        else:
            rom_score = int(round(32 + rom_clamped * 8))
            if rom_score < 40:
                reasons.append(f"Hareket acikligi sinirda kaldi (-{40 - rom_score})")

        form_score = 35
        if compensations or comp_ratio > 0.05:
            ratio_penalty = int(round(comp_ratio * 25))
            count_penalty = min(15, len(compensations) * 6)
            form_penalty = min(35, max(10, ratio_penalty + count_penalty))
            form_score = max(0, 35 - form_penalty)
            comp_str = ", ".join(compensations[:2]) if compensations else "Durus bozuklugu"
            reasons.append(f"{comp_str} (-{form_penalty})")

        tempo_score = 25
        if rep_duration < 1.2:
            tempo_score -= 15
            reasons.append("Hareket cok hizli ve kontrolsuz (-15)")
        elif rep_duration < 1.8:
            tempo_score -= 6
            reasons.append("Hareket biraz hizli yapildi (-6)")
        elif rep_duration > 9.0:
            tempo_score -= 5
            reasons.append("Hareket cok uzun surdu (-5)")

        if not held_at_peak:
            tempo_score -= 8
            reasons.append("Tepe noktada yeterince beklenmedi (-8)")

        if jitter_count >= 3:
            jit_pen = min(12, jitter_count * 3)
            tempo_score -= jit_pen
            reasons.append(f"Titrek / sallamasyon hareket (-{jit_pen})")

        tempo_score = max(0, tempo_score)
        score = max(0, min(100, rom_score + form_score + tempo_score))
        self.last_score = score
        self.deductions = reasons
        return score, reasons

    def get_live_quality_indicator(self, compensations, is_visible, pose_valid=True):
        if not is_visible:
            return 0, "Yetersiz Goruntu"
        if not pose_valid:
            return 25, "Yanlis Hareket"
        if compensations:
            return 55, "Form Bozuk"
        return 95, "Form Dogru"

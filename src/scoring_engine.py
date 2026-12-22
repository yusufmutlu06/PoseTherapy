class ScoringEngine:
    def __init__(self):
        self.last_score = 0
        self.deductions = []
        self.live_ema = None

    def reset_live(self):
        self.live_ema = None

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

    def get_live_quality_indicator(self, compensations, is_visible, pose_valid=True, analysis=None, state="START"):
        if not is_visible:
            self.live_ema = None
            return 0, "Yetersiz Goruntu"

        if analysis is None:
            self.live_ema = None
            if not pose_valid:
                return 25, "Yanlis Pozisyon"
            return 0, "Beklemede"

        form_pen = float(analysis.get('form_penalty', 0.0))
        if form_pen <= 0.0 and compensations:
            form_pen = min(30.0, len(compensations) * 12.0)

        angle = float(analysis.get('angle', 0.0))
        start_th = float(analysis.get('start_thresh', 0.0))
        peak_th = float(analysis.get('peak_thresh', 90.0))
        is_inc = bool(analysis.get('is_increasing', True))
        span = max(1.0, abs(peak_th - start_th))
        raw_prog = (angle - start_th) / span if is_inc else (start_th - angle) / span
        rom_prog = max(0.0, min(1.0, raw_prog))

        if not pose_valid:
            raw_score = max(15.0, min(42.0, 42.0 - form_pen * 0.4))
        elif state == "START":
            raw_score = max(30.0, min(88.0, 88.0 - form_pen))
        else:
            base_form = max(0.0, 76.0 - form_pen)
            rom_bonus = rom_prog * 24.0
            raw_score = max(15.0, min(100.0, base_form + rom_bonus))

        if self.live_ema is None:
            self.live_ema = raw_score
        else:
            self.live_ema = 0.28 * raw_score + 0.72 * self.live_ema

        score = int(round(max(0.0, min(100.0, self.live_ema))))

        if not pose_valid:
            return score, "Yanlis Pozisyon"
        if state == "START":
            return score, "Hazir" if score >= 75 else "Pozisyonu Duzelt"
        if score >= 88:
            return score, "Cok Iyi"
        if score >= 74:
            return score, "Iyi Form"
        if score >= 55:
            return score, "Duzeltme Gerekli"
        return score, "Form Bozuk"

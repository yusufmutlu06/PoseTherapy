import cv2
import numpy as np

EXERCISE_GUIDES = {
    "Shoulder Abduction": {
        "tr_name": "Omuz Abduksiyon (Yana Kaldirma)",
        "desc": "Kolu govde yanindan yana dogru yukari kaldirma hareketi.",
        "start_pos": "Kollar govde yaninda serbest, avuclar ice donuk, govde dik.",
        "target_pos": "Dirsegi bukmeden kolu yana dogru omuz hizasina (90 derece ve uzeri) kaldirin.",
        "tips": [
            "Dirseginizi duz tutun, bukmeyin.",
            "Govdenizi diger tarafa egmeyin.",
            "Omuzunuzu kulaginiza dogru yukari cekmeyin."
        ],
        "anim_type": "shoulder_abduction"
    },
    "Shoulder Flexion": {
        "tr_name": "Omuz Fleksiyon (One Kaldirma)",
        "desc": "Kolu govde onunden yukari dogru duz sekilde kaldirma hareketi.",
        "start_pos": "Ayakta veya oturarak dik durun, kol govde yaninda asagi uzanmis.",
        "target_pos": "Dirsek duz kalacak sekilde kolu one dogru en az 90 derece yukari kaldirin.",
        "tips": [
            "Dirseginizi kirmadan kolu kaldirin.",
            "Belinizi ve govdenizi geriye yaslamayin."
        ],
        "anim_type": "shoulder_flexion"
    },
    "Shoulder Extension": {
        "tr_name": "Omuz Ekstansiyon (Arkaya Goturme)",
        "desc": "Kolu govde yanindan geriye dogru acma hareketi.",
        "start_pos": "Dik durun, kollar yanda serbest.",
        "target_pos": "Dirsek duzken kolu geriye dogru 45 dereceye kadar goturun.",
        "tips": [
            "Govdenizi one dogru egmeyin.",
            "Hareketi yavas ve kontrollu yapin."
        ],
        "anim_type": "shoulder_extension"
    },
    "Shoulder Rotation": {
        "tr_name": "Omuz Rotasyonu (Ic-Dis Donus)",
        "desc": "Dirsek 90 derece bukulu iken on kolu ice ve disa cevirme hareketi.",
        "start_pos": "Dirsek govdeye yapisik ve 90 derece bukulu, on kol onde.",
        "target_pos": "Dirsegi govdeden ayirmadan on kolu yanlara dogru dondurun.",
        "tips": [
            "Dirseginizi 90 derecede ve govde yaninda sabit tutun.",
            "Bileginizi bukmeyin."
        ],
        "anim_type": "shoulder_rotation"
    },
    "Shoulder Scaption": {
        "tr_name": "Omuz Skapsiyon (Capraz Kaldirma)",
        "desc": "Kollari govde onunden 30-45 derece capraz acida yukari kaldirma hareketi.",
        "start_pos": "Kollar govde yaninda serbest, basparmaklar yukari bakar, govde dik.",
        "target_pos": "Dirsekler duz sekilde kollari 30-45 derece capraz one dogru omuz hizasina kaldirin.",
        "tips": [
            "Dirseklerinizi duz tutun.",
            "Omuzlarinizi kulaklariniza dogru cekmeyin."
        ],
        "anim_type": "shoulder_abduction"
    },
    "Wall Slide": {
        "tr_name": "Duvar Kaydirma (Wall Slide)",
        "desc": "Iki kolu esit sekilde yukari dogru kaydirarak kurek kemigini calistirma.",
        "start_pos": "Kollar W pozisyonunda omuz hizasinda baslar.",
        "target_pos": "Iki kolu esit yukseklikte yukari Y pozisyonuna (120+ derece) kaydirin.",
        "tips": [
            "Sag ve sol kolunuzu esit yukseklikte kaldirin.",
            "Omuzlarinizi sikistirmayin."
        ],
        "anim_type": "wall_slide"
    },
    "Biceps Curl": {
        "tr_name": "Biceps Curl (Dirsek Bukme)",
        "desc": "Ust kol sabitken dirsegi bukerek on kolu omuza yaklastirma.",
        "start_pos": "Kol asagi dogru duz (140+ derece acik).",
        "target_pos": "Dirsegi bukerek eli omuz hizasina (45 derece ve alti) getirin.",
        "tips": [
            "Govdenizi sallayarak ivme almayin.",
            "Inerken kolu kontrollu indirin."
        ],
        "anim_type": "biceps_curl"
    },
    "Triceps Extension": {
        "tr_name": "Triceps Extension (Dirsek Acma)",
        "desc": "Bukulu olan dirsegi tamamen duzlestirme egzersizi.",
        "start_pos": "Dirsek yaklasik 85-90 derece bukulu.",
        "target_pos": "Dirsegi tamamen acarak 150 derece ve uzerine getirin.",
        "tips": [
            "Govdenizi dik tutun.",
            "Dirsegi tam acik konumda kisa sure bekletin."
        ],
        "anim_type": "triceps_extension"
    },
    "Squat": {
        "tr_name": "Derin Squat (Comelme)",
        "desc": "Kalca ve dizleri esit sekilde bukerek kontrollu comelme hareketi.",
        "start_pos": "Ayaklar omuz genisliginde acik, govde dik.",
        "target_pos": "Kalca geriye giderek diz acisini 100 derece ve altina indirin.",
        "tips": [
            "Iki dizinize esit yuk verin.",
            "Govdenizi yana egmeyin, dik tutun.",
            "Dizlerinizi ice dogru kacirmayin."
        ],
        "anim_type": "squat"
    },
    "Forward Lunge": {
        "tr_name": "Duz Cizgi / Ileri Lunge",
        "desc": "Bir adim one atarak iki dizi kontrollu sekilde bukme hareketi.",
        "start_pos": "Dik durusta bir ayak onde, diger ayak arkada.",
        "target_pos": "Ondeki diz 95 derece civarina gelene kadar asagi inin.",
        "tips": [
            "Govdenizi yana veya one fazla egmeyin.",
            "Dengenizi koruyun."
        ],
        "anim_type": "lunge"
    },
    "Side Lunge": {
        "tr_name": "Yan Lunge",
        "desc": "Yana genis adim atarak aktif diz uzerine cokme hareketi.",
        "start_pos": "Ayaklar bitisik ve govde dik.",
        "target_pos": "Bir bacagi yana acip dizi 105 dereceye bukerken diger bacagi duz tutun.",
        "tips": [
            "Diger bacaginizi mutlaka duz tutun.",
            "Govdenizi merkezde dik tutun."
        ],
        "anim_type": "side_lunge"
    },
    "Single Leg Balance": {
        "tr_name": "Tek Bacak Denge",
        "desc": "Bir ayagi yerden kaldirip tek bacak uzerinde denge saglama.",
        "start_pos": "Iki ayak yerde, govde dik.",
        "target_pos": "Bir ayagi yerden yukari kaldirip govdeyi egmeden bekleyin.",
        "tips": [
            "Govdenizi yana yatirmayin.",
            "Kalca hizanizi duz tutun."
        ],
        "anim_type": "single_leg_balance"
    },
    "Standing Hip Abduction": {
        "tr_name": "Ayakta Kalca Abduksiyon",
        "desc": "Ayakta dururken bir bacagi diz duz sekilde yana acma hareketi.",
        "start_pos": "Iki ayak yerde, govde dik.",
        "target_pos": "Bacagi yana dogru acarak kalca acisini 115 derece uzerine cikarin.",
        "tips": [
            "Govdenizi karsi tarafa kaydirmayin.",
            "Diziniz duz kalsin."
        ],
        "anim_type": "hip_abduction"
    },
    "Straight Leg Raise": {
        "tr_name": "Duz Bacak Kaldirma",
        "desc": "Dizi hic bukmeden bacagi one dogru duz sekilde kaldirma.",
        "start_pos": "Bacaklar duz ve bitisik.",
        "target_pos": "Dizi duz tutarak bacagi yukari (kalca acisi <= 115 derece) kaldirin.",
        "tips": [
            "Dizinizi bukmeden bacagi duz kaldirin.",
            "Govdenizi dik tutun."
        ],
        "anim_type": "leg_raise"
    },
    "Calf Raise": {
        "tr_name": "Parmak Ucu Yukselme",
        "desc": "Topuklari yerden kaldirarak ayak bilegi ve baldır guclendirme.",
        "start_pos": "Topuklar tamamen yerde.",
        "target_pos": "Parmak ucunda yukselip topuklari mumkun oldugunca yukari kaldirin.",
        "tips": [
            "Yukselirken dizlerinizi bukmeyin.",
            "Inerken kontrollu inin."
        ],
        "anim_type": "calf_raise"
    },
    "Sit to Stand": {
        "tr_name": "Otur-Kalk",
        "desc": "Sandalyeden kontrollu sekilde kalkip tekrar oturma hareketi.",
        "start_pos": "Dik oturur pozisyonda veya ayakta hazir.",
        "target_pos": "Iki bacaga esit yuk vererek kalkin ve kontrollu oturun.",
        "tips": [
            "Iki dizinize esit yuk verin.",
            "Govdenizi yana egmeyin."
        ],
        "anim_type": "squat"
    }
}

def to_px(lm_point, w, h):
    return (int(lm_point['x'] * w), int(lm_point['y'] * h))

def draw_dashed_line(img, pt1, pt2, color, thickness=2, dash_len=10):
    dist = np.hypot(pt2[0] - pt1[0], pt2[1] - pt1[1])
    if dist < 2:
        return
    num_dashes = max(1, int(dist / dash_len))
    for i in range(0, num_dashes, 2):
        s = i / num_dashes
        e = min(1.0, (i + 1) / num_dashes)
        p_start = (int(pt1[0] + (pt2[0] - pt1[0]) * s), int(pt1[1] + (pt2[1] - pt1[1]) * s))
        p_end = (int(pt1[0] + (pt2[0] - pt1[0]) * e), int(pt1[1] + (pt2[1] - pt1[1]) * e))
        cv2.line(img, p_start, p_end, color, thickness)

def draw_correction_overlay(frame, lm, active_exercise, analysis):
    if not lm or not analysis:
        return

    h, w, _ = frame.shape
    side = analysis.get('active_side', 'right')
    comps = analysis.get('compensations', [])
    target_met = analysis.get('target_met', False)

    ghost_color = (0, 255, 120) if target_met else (0, 220, 180)
    error_color = (0, 60, 255)

    r_sh = to_px(lm[12], w, h)
    l_sh = to_px(lm[11], w, h)
    r_el = to_px(lm[14], w, h)
    l_el = to_px(lm[13], w, h)
    r_wr = to_px(lm[16], w, h)
    l_wr = to_px(lm[15], w, h)
    r_hip = to_px(lm[24], w, h)
    l_hip = to_px(lm[23], w, h)
    r_knee = to_px(lm[26], w, h)
    l_knee = to_px(lm[25], w, h)
    r_ank = to_px(lm[28], w, h)
    l_ank = to_px(lm[27], w, h)

    mid_sh = ((r_sh[0] + l_sh[0]) // 2, (r_sh[1] + l_sh[1]) // 2)
    mid_hip = ((r_hip[0] + l_hip[0]) // 2, (r_hip[1] + l_hip[1]) // 2)
    spine_h = max(40, int(np.hypot(mid_sh[0] - mid_hip[0], mid_sh[1] - mid_hip[1])))

    ideal_top = (mid_hip[0], max(20, mid_hip[1] - spine_h))
    draw_dashed_line(frame, mid_hip, ideal_top, (180, 255, 180), 2, 10)

    if active_exercise in ("Shoulder Abduction", "Shoulder Flexion", "Shoulder Scaption"):
        sh = r_sh if side == "right" else l_sh
        wr = r_wr if side == "right" else l_wr
        arm_len = max(60, int(np.hypot(wr[0] - sh[0], wr[1] - sh[1])))
        direction = -1 if sh[0] < mid_sh[0] else 1
        target_90 = (sh[0] + direction * arm_len, sh[1])
        rad_high = np.radians(150)
        target_high = (
            int(sh[0] + direction * arm_len * np.sin(rad_high)),
            int(sh[1] + arm_len * np.cos(rad_high))
        )
        draw_dashed_line(frame, sh, target_90, ghost_color, 2, 12)
        draw_dashed_line(frame, sh, target_high, ghost_color, 3, 12)
        cv2.circle(frame, target_high, 12, ghost_color, 2)
        cv2.putText(frame, "Hedef 90-150", (target_high[0] - 45, max(25, target_high[1] - 16)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, ghost_color, 2)

    elif active_exercise == "Shoulder Extension":
        sh = r_sh if side == "right" else l_sh
        wr = r_wr if side == "right" else l_wr
        arm_len = max(60, int(np.hypot(wr[0] - sh[0], wr[1] - sh[1])))
        face_dir = 1 if lm[0]['x'] > (lm[12]['x'] if side == "right" else lm[11]['x']) else -1
        back_dir = -face_dir
        rad = np.radians(45)
        target_pt = (
            int(sh[0] + back_dir * arm_len * np.sin(rad)),
            int(sh[1] + arm_len * np.cos(rad))
        )
        draw_dashed_line(frame, sh, target_pt, ghost_color, 3, 10)
        cv2.circle(frame, target_pt, 12, ghost_color, 2)
        cv2.putText(frame, "Hedef 45", (target_pt[0] - 30, target_pt[1] + 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, ghost_color, 2)

    elif active_exercise == "Wall Slide":
        for sh, wr in [(r_sh, r_wr), (l_sh, l_wr)]:
            arm_len = max(60, int(np.hypot(wr[0] - sh[0], wr[1] - sh[1])))
            target_pt = (sh[0], max(20, sh[1] - arm_len))
            draw_dashed_line(frame, sh, target_pt, ghost_color, 3, 10)
            cv2.circle(frame, target_pt, 10, ghost_color, 2)

    elif active_exercise == "Biceps Curl":
        sh = r_sh if side == "right" else l_sh
        el = r_el if side == "right" else l_el
        wr = r_wr if side == "right" else l_wr
        forearm_len = max(45, int(np.hypot(wr[0] - el[0], wr[1] - el[1])))
        target_pt = (el[0] + int((sh[0] - el[0]) * 0.4), max(20, el[1] - int(forearm_len * 0.85)))
        draw_dashed_line(frame, el, target_pt, ghost_color, 3, 10)
        cv2.circle(frame, target_pt, 10, ghost_color, 2)

    elif active_exercise == "Triceps Extension":
        sh = r_sh if side == "right" else l_sh
        el = r_el if side == "right" else l_el
        wr = r_wr if side == "right" else l_wr
        forearm_len = max(45, int(np.hypot(wr[0] - el[0], wr[1] - el[1])))
        target_pt = (el[0], min(h - 20, el[1] + forearm_len))
        draw_dashed_line(frame, el, target_pt, ghost_color, 3, 10)
        cv2.circle(frame, target_pt, 10, ghost_color, 2)

    elif active_exercise in ("Squat", "Sit to Stand"):
        target_y = (r_knee[1] + l_knee[1]) // 2
        draw_dashed_line(frame, (max(20, r_knee[0] - 40), target_y),
                         (min(w - 20, l_knee[0] + 40), target_y), ghost_color, 2, 12)
        cv2.putText(frame, "Hedef Derinlik", (mid_hip[0] - 55, target_y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, ghost_color, 2)

    elif active_exercise in ("Forward Lunge", "Side Lunge"):
        knee = r_knee if side == "right" else l_knee
        cv2.circle(frame, knee, 14, ghost_color, 2)

    elif active_exercise in ("Standing Hip Abduction", "Straight Leg Raise"):
        hip = r_hip if side == "right" else l_hip
        ank = r_ank if side == "right" else l_ank
        leg_len = max(80, int(np.hypot(ank[0] - hip[0], ank[1] - hip[1])))
        direction = -1 if hip[0] < mid_hip[0] else 1
        angle_rad = np.radians(40)
        target_pt = (
            int(hip[0] + direction * leg_len * np.sin(angle_rad)),
            int(hip[1] + leg_len * np.cos(angle_rad))
        )
        draw_dashed_line(frame, hip, target_pt, ghost_color, 3, 10)
        cv2.circle(frame, target_pt, 12, ghost_color, 2)

    for comp in comps:
        low = comp.lower()
        if "dirseg" in low or "kırma" in low or "kirma" in low:
            el = r_el if side == "right" else l_el
            cv2.circle(frame, el, 22, error_color, 3)
            cv2.putText(frame, "Dirsegi Duzelt!", (el[0] - 45, el[1] - 28),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, error_color, 2)
        elif "govde" in low or "egme" in low or "dik" in low or "egilme" in low or "kaydirma" in low or "sallama" in low:
            cv2.line(frame, mid_hip, mid_sh, error_color, 4)
            cv2.arrowedLine(frame, mid_sh, ideal_top, error_color, 3, tipLength=0.35)
            cv2.putText(frame, "Govdeyi Duzelt!", (mid_sh[0] - 55, mid_sh[1] - 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, error_color, 2)
        elif "omuz" in low:
            sh = r_sh if side == "right" else l_sh
            cv2.circle(frame, sh, 20, error_color, 3)
            cv2.arrowedLine(frame, sh, (sh[0], sh[1] + 45), error_color, 3, tipLength=0.35)
        elif "diz" in low or "esit" in low:
            cv2.circle(frame, r_knee, 20, error_color, 3)
            cv2.circle(frame, l_knee, 20, error_color, 3)
            cv2.putText(frame, "Dizi Duzelt!", (mid_hip[0] - 45, r_knee[1] - 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, error_color, 2)
        elif "bacak" in low:
            other_knee = l_knee if side == "right" else r_knee
            cv2.circle(frame, other_knee, 20, error_color, 3)

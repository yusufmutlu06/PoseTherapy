import cv2
from src.rehab_session import RehabSession

def main():
    session = RehabSession()

    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap = cv2.VideoCapture(0)

    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    for _ in range(5):
        cap.read()

    cv2.namedWindow("PoseTherapy - Fizik Tedavi Takip", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("PoseTherapy - Fizik Tedavi Takip", 960, 640)

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        h, w, _ = frame.shape
        frame, status = session.process_frame(frame)

        cv2.rectangle(frame, (10, 10), (w - 10, 155), (25, 25, 25), -1)

        ex_text = f"Hareket: {status['active_exercise']} ({status['state']})"
        cv2.putText(frame, ex_text, (25, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 0), 2)

        rep_text = f"Tekrar: {status['rep_count']}  |  Son Skor: %{status['last_score']}"
        cv2.putText(frame, rep_text, (25, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.70, (255, 255, 0), 2)

        feedback = status['feedback']
        fb_color = (0, 140, 255) if status['compensations'] or not status['is_visible'] else (255, 255, 255)
        cv2.putText(frame, f"Geri Bildirim: {feedback}", (25, 115), cv2.FONT_HERSHEY_SIMPLEX, 0.65, fb_color, 2)

        if status['last_deductions']:
            ded_text = "Kesintiler: " + " | ".join(status['last_deductions'])
            cv2.putText(frame, ded_text[:85], (25, 142), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (120, 180, 255), 1)

        if status['angle'] > 0:
            ang_text = f"Aci: {int(status['angle'])} deg"
            cv2.putText(frame, ang_text, (w - 200, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.70, (0, 240, 255), 2)

        cv2.putText(frame, "Cikis: q", (w - 120, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (180, 180, 180), 1)

        cv2.imshow("PoseTherapy - Fizik Tedavi Takip", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    session.close()
    cap.release()
    cv2.destroyAllWindows()

if __name__ == '__main__':
    main()

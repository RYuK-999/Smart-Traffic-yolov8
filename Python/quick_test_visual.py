# quick_test_visual.py
import cv2
from visual_detector import VisualDetector

def main():
    vd = VisualDetector(
        model_path='best.pt',
        conf_threshold=0.4,        # increase slightly
        target_names=['ambulance'],
        min_edge_density=0.03,     # more strict edges
        max_white_ratio=0.6,       # less tolerant of white areas
        need_consecutive=3         # must detect 3 frames in a row
    )

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise SystemExit("Cannot open webcam")

    print("Press 'q' to quit.")
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        found, dets, results = vd.detect_ambulance(frame)
        annotated = results.plot() if hasattr(results, 'plot') else frame

        txt = f"Ambulance Detected: {'YES' if found else 'NO'}"
        color = (0,255,0) if found else (0,0,255)
        cv2.putText(annotated, txt, (10,30), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)

        cv2.imshow("Visual Filter Test - press 'q' to quit", annotated)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()

# visual_detector.py
from ultralytics import YOLO
import numpy as np
import cv2

class VisualDetector:
    def __init__(
        self,
        model_path='best.pt',
        conf_threshold=0.4,
        target_names=None,
        min_area_ratio=0.01,     # reject boxes smaller than 1% of frame
        max_area_ratio=0.7,      # reject boxes larger than 70% of frame (walls)
        max_white_ratio=0.6,    # if >75% pixels are near white and low texture -> reject
        min_edge_density=0.03,   # proportion of edge pixels required inside box
        need_consecutive=3,      # require N consecutive positive frames
        check_red_mark=False     # optional: require some red pixels inside box
    ):
        print(f"[VisualDetector] Loading YOLO model from: {model_path}")
        self.model = YOLO(model_path)
        self.conf_threshold = conf_threshold
        self.min_area_ratio = float(min_area_ratio)
        self.max_area_ratio = float(max_area_ratio)
        self.max_white_ratio = float(max_white_ratio)
        self.min_edge_density = float(min_edge_density)
        self.need_consecutive = int(need_consecutive)
        self.check_red_mark = bool(check_red_mark)

        # normalize class names
        if isinstance(self.model.names, dict):
            self.names = {int(k): v.lower() for k, v in self.model.names.items()}
        else:
            self.names = {i: n.lower() for i, n in enumerate(self.model.names)}

        if target_names is None:
            if 'ambulance' in self.names.values():
                self.target_labels = {'ambulance'}
            else:
                self.target_labels = set(self.names.values())
        else:
            self.target_labels = {t.lower() for t in target_names}

        print("[VisualDetector] Model classes:", self.names)
        print("[VisualDetector] Target labels:", self.target_labels)
        print("[VisualDetector] Conf threshold:", self.conf_threshold)

        self._streak = 0  # visual confirmation streak

    # ------------- helpers for post-filters -------------
    def _box_filters(self, frame, box_xyxy):
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = [int(v) for v in box_xyxy]
        x1 = max(0, min(x1, w-1)); x2 = max(0, min(x2, w-1))
        y1 = max(0, min(y1, h-1)); y2 = max(0, min(y2, h-1))
        if x2 <= x1 or y2 <= y1:
            return False

        crop = frame[y1:y2, x1:x2]
        area = (x2 - x1) * (y2 - y1)
        area_ratio = area / float(w * h)

        # size gate
        if area_ratio < self.min_area_ratio or area_ratio > self.max_area_ratio:
            return False

        # whiteness + texture gate
        # convert to HSV for saturation/value checks
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        H, S, V = cv2.split(hsv)
        # white-ish pixels: high V, low S
        white_mask = (V > 200) & (S < 40)
        white_ratio = float(np.mean(white_mask))

        # edge density: use Canny and count edge pixels
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 80, 160, L2gradient=True)
        edge_density = float(np.mean(edges > 0))

        # optional: look for some red (common livery/markings)
        red_ok = True
        if self.check_red_mark:
            # red in HSV is split across 0..10 and 170..180
            lower1 = np.array([0, 90, 80]);   upper1 = np.array([10, 255, 255])
            lower2 = np.array([170, 90, 80]); upper2 = np.array([180, 255, 255])
            mask1 = cv2.inRange(hsv, lower1, upper1)
            mask2 = cv2.inRange(hsv, lower2, upper2)
            red_ratio = float(np.mean((mask1 > 0) | (mask2 > 0)))
            red_ok = red_ratio > 0.01  # at least 1% red pixels

        # reject big smooth white planes
        if white_ratio > self.max_white_ratio and edge_density < self.min_edge_density:
            return False

        if edge_density < self.min_edge_density:
            return False

        if not red_ok:
            return False

        return True

    # ------------- main detect API -------------
    def detect_ambulance(self, frame):
        """
        Returns: (found: bool, dets: list[dict], results_obj)
        found is AFTER post-filters + streak logic.
        """
        results = self.model(frame, verbose=False)[0]
        boxes = getattr(results, "boxes", None)

        det_list = []
        any_passed = False

        if boxes is not None and len(boxes) > 0:
            # pull arrays
            try:
                confs = boxes.conf.cpu().numpy()
                cls_ids = boxes.cls.cpu().numpy().astype(int)
                xyxy = boxes.xyxy.cpu().numpy()
            except Exception:
                confs = np.array(boxes.conf)
                cls_ids = np.array(boxes.cls).astype(int)
                xyxy  = np.array(boxes.xyxy)

            h, w = frame.shape[:2]

            for conf, cls_id, bb in zip(confs, cls_ids, xyxy):
                label = self.names.get(int(cls_id), str(cls_id)).lower()
                det = {"label": label, "conf": float(conf), "xyxy": bb.tolist()}
                det_list.append(det)

                if conf < self.conf_threshold:
                    continue
                if label not in self.target_labels:
                    continue

                # Post-filter the box
                if self._box_filters(frame, bb):
                    any_passed = True

        # Streak logic (temporal smoothing)
        if any_passed:
            self._streak += 1
        else:
            self._streak = 0

        found = self._streak >= self.need_consecutive
        return found, det_list, results

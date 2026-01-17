import cv2
import numpy as np
import math

# 
# Helper class for tracking individual objects using Kalman Filter
# This smoothes out the detection noise and predicts position when detection is missed
class KalmanTracker:
    def __init__(self, start_x, start_y):
        # Initialize Kalman Filter with 4 dynamic parameters (x, y, dx, dy) and 2 measurement parameters (x, y)
        self.kf = cv2.KalmanFilter(4, 2)
        
        # Measurement matrix: we only measure position (x, y), not velocity
        self.kf.measurementMatrix = np.array([
            [1, 0, 0, 0],
            [0, 1, 0, 0]
        ], np.float32)

        # Transition matrix: defines how state changes. 
        # x_new = x + dx, y_new = y + dy (Constant velocity model)
        self.kf.transitionMatrix = np.array([
            [1, 0, 1, 0],
            [0, 1, 0, 1],
            [0, 0, 1, 0],
            [0, 0, 0, 1]
        ], np.float32)
        
        # Process noise covariance (trust in the model)
        self.kf.processNoiseCov = np.eye(4, dtype=np.float32) * 0.03

        # Initial state
        self.kf.statePost = np.array([start_x, start_y, 0, 0], np.float32)
        
        self.age = 0           # How many frames this tracker has been alive
        self.missing_count = 0 # How many consecutive frames the object was not detected

    # Estimate next position
    def predict(self):
        prediction = self.kf.predict().flatten()
        return (int(prediction[0]), int(prediction[1]))

    # Update the filter with actual detected coordinates
    def correct(self, x, y):
        measurement = np.array([[np.float32(x)], [np.float32(y)]])
        self.kf.correct(measurement)
        self.missing_count = 0
        self.age += 1

class Solution:
    def forward(self, video_path):

        # Open video capture
        cap = cv2.VideoCapture(video_path)
        # 
        # MOG2 Background subtractor to isolate moving objects
        algo = cv2.createBackgroundSubtractorMOG2(history=500, varThreshold=50, detectShadows=True)
        observed_areas = []
        
        # We will use the first 25% of the video to "calibrate" the scene
        # This helps us determine the direction of traffic flow automatically
        calibration_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))/4

        flow_vectors = []     
        all_centroids = []    
        calib_trackers = []
        frame_idx = 0
        
        # --- PHASE 1: CALIBRATION ---
        while True:
            ret, frame = cap.read()
            if not ret or frame_idx >= calibration_frames:
                break
            frame_idx += 1
            height, width, _ = frame.shape

            curr_cents = []

            # Preprocessing: Grayscale -> Blur to reduce noise
            grey = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            blur = cv2.GaussianBlur(grey, (3, 3), 5)
            
            # Apply background subtraction
            img_sub = algo.apply(blur)
            
            # Morphological operations to fill gaps in detected objects
            dilat = cv2.dilate(img_sub, np.ones((5, 5)))
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
            dilat = cv2.morphologyEx(dilat, cv2.MORPH_CLOSE, kernel)

            # Find contours of moving objects
            contours, _ = cv2.findContours(dilat, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
            for c in contours:
                area = cv2.contourArea(c)
                # Filter out very small noise
                if area > height*width*0.005:
                    observed_areas.append(area)
                    bx, by, bw, bh = cv2.boundingRect(c)
                    cx, cy = int(bx + bw/2), int(by + bh/2)
                    all_centroids.append((cx,cy))
                    curr_cents.append((cx,cy))

            # Simple tracking logic for calibration phase to determine flow direction
            if calib_trackers and curr_cents:
                for old_cx,old_cy in calib_trackers:
                    closest_dist=100
                    best_match=None
                    # Find closest new centroid to old centroid
                    for curr_cx,curr_cy in curr_cents:
                        dist=math.hypot(curr_cx-old_cx,curr_cy-old_cy)
                        if dist<closest_dist:
                            closest_dist=dist
                            best_match=(curr_cx,curr_cy)
                    
                    # Calculate vector (dx, dy)
                    if best_match:
                        dx=best_match[0]-old_cx
                        dy=best_match[1]-old_cy
                        if abs(dx) > 1 or abs(dy) > 1:
                            flow_vectors.append((dx, dy))

            calib_tracker=curr_cents

        cap.release()
        
        # Calculate average flow direction (unit vector vx, vy)
        if len(flow_vectors) > 10:
            avg_dx = np.mean([v[0] for v in flow_vectors])
            avg_dy = np.mean([v[1] for v in flow_vectors])
        else:
            # Fallback if no motion detected (assume vertical flow)
            avg_dx, avg_dy = 0, -1 

        mag = math.sqrt(avg_dx**2 + avg_dy**2)
        if mag == 0: mag = 1
        vx,vy = (avg_dx / mag, avg_dy / mag)
        
        # Determine the "center of traffic" to place our counting line
        if all_centroids:
            avg_x = int(np.mean([c[0] for c in all_centroids]))
            avg_y = int(np.mean([c[1] for c in all_centroids]))
            lx,ly = (avg_x, avg_y)
        else:
            lx,ly = (w // 2, h // 2)
   
        # Function to determine which side of the line a point is on
        # Uses dot product logic perpendicular to flow direction
        def get_position_score(x, y):
             return (x - lx) * vx + (y - ly) * vy
        
       
        # Set dynamic area threshold based on observed vehicles
        if len(observed_areas) > 5:
            median_area = np.median(observed_areas)
            min_contour_area = median_area * 0.5
            
        else:
            min_contour_area = (height*width)/800

        

        # --- PHASE 2: COUNTING ---
        # Re-open video to process from the start
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            return 0

        # Reset subtractor for fresh run
        algo = cv2.createBackgroundSubtractorMOG2(history=500, varThreshold=50, detectShadows=True)

        vehicle_count = 0
        trackers = [] 
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            height, width, _ = frame.shape
            
            # Image Pre-processing
            grey = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            blur = cv2.GaussianBlur(grey, (5, 5), 5)
            
            img_sub = algo.apply(blur)
            
            # Stronger dilation to merge separated parts of the same vehicle
            dilat = cv2.dilate(img_sub, np.ones((5, 5)))
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
            dilat = cv2.morphologyEx(dilat, cv2.MORPH_CLOSE, kernel)
            dilat = cv2.morphologyEx(dilat, cv2.MORPH_CLOSE, kernel)
            
            contours, _ = cv2.findContours(dilat, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)

            detections = []
            for c in contours:
                # Ignore small objects
                if cv2.contourArea(c) < min_contour_area: 
                    continue
                (x, y, w, h) = cv2.boundingRect(c)
                cx, cy = int(x + w/2), int(y + h/2)
                detections.append((cx, cy))
                
               

            # --- TRACKING LOGIC ---
            # Save previous positions before update
            last_known_pos = {}
            for t in trackers:
                last_known_pos[id(t)] = (t.kf.statePost[0], t.kf.statePost[1])
            
            # 1. Predict new locations for existing trackers
            for t in trackers:
                t.predict()

            if len(trackers) == 0:
                # If no trackers exist, create new ones for all detections
                for det in detections:
                    t = KalmanTracker(det[0], det[1])
                    trackers.append(t)
            else:
                used_trackers = [] 
                
                # 2. Associate detections to trackers using Euclidean distance
                for det in detections:
                    cx, cy = det
                    best_tracker = None
                    min_dist = 120 # Distance threshold for matching

                    for t in trackers:
                        t_id=id(t)
                        if t in used_trackers: 
                            continue 
                        if t_id not in last_known_pos:
                            continue
                        
                        # Compare detection to Kalman prediction
                        pred_x, pred_y = t.kf.statePost[0], t.kf.statePost[1]
                        dist = math.hypot(cx - pred_x, cy - pred_y)
                        
                        if dist < min_dist:
                            min_dist = dist
                            best_tracker = t

                    if best_tracker:
                        # Found a match, correct the Kalman Filter
                        best_tracker.correct(cx, cy)
                        used_trackers.append(best_tracker)
                        
                        # --- COUNTING LOGIC ---
                        # Check if the tracker crossed the virtual line
                        curr_x = best_tracker.kf.statePost[0]
                        curr_y = best_tracker.kf.statePost[1]
                        
                        prev_x,prev_y=last_known_pos[id(best_tracker)]
                        
                        # Calculate position score relative to line
                        prev_score = get_position_score(prev_x, prev_y)
                        curr_score = get_position_score(curr_x, curr_y)
                        
                        # If signs differ, they crossed the line
                        if np.sign(prev_score)!=np.sign(curr_score):
                            # Ensure it's not a noise tracker (must be older than 5 frames)
                            if best_tracker.age > 5:
                                vehicle_count += 1
                               
                    else:
                        # No match found, create new tracker
                        new_t = KalmanTracker(cx, cy)
                        trackers.append(new_t)

                # Update missing count for unmatched trackers
                for t in trackers:
                    if t not in used_trackers:
                        t.missing_count += 1
            
            # Remove trackers that have been lost for too long
            trackers = [t for t in trackers if t.missing_count < 15]

           

        cap.release()
        cv2.destroyAllWindows()
        return vehicle_count
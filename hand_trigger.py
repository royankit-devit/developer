import cv2
import mediapipe as mp
import pyautogui
import math
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# Prevent accidental program lockup at screen corners
pyautogui.FAILSAFE = False
# Reduce delay between pyautogui actions for snappy performance
pyautogui.PAUSE = 0

# Get screen width and height
screen_w, screen_h = pyautogui.size()

# Load MediaPipe model
base_options = python.BaseOptions(
    model_asset_path="hand_landmarker.task"
)
options = vision.HandLandmarkerOptions(
    base_options=base_options,
    num_hands=1,
    running_mode=vision.RunningMode.VIDEO
)
detector = vision.HandLandmarker.create_from_options(options)

camera = cv2.VideoCapture(0)
frame_count = 0

# Mouse smoothing variables
prev_x, prev_y = 0, 0
cloc_x, cloc_y = 0, 0
smooth_value = 4  # Lower values = faster cursor; Higher values = smoother cursor

# Click state flag to prevent continuous clicking while holding the pinch
clicked = False

while True:
    success, frame = camera.read()
    if not success:
        print("Camera not working")
        break

    frame = cv2.flip(frame, 1)
    frame_h, frame_w, _ = frame.shape
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    
    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb_frame
    )

    result = detector.detect_for_video(mp_image, frame_count)
    frame_count += 1

    gesture = "NO HAND"

    if result.hand_landmarks:
        for hand_landmarks in result.hand_landmarks:
            
            # Draw points
            for landmark in hand_landmarks:
                x = int(landmark.x * frame_w)
                y = int(landmark.y * frame_h)
                cv2.circle(frame, (x, y), 3, (0, 255, 0), -1)

            # Get coordinates for Index Tip (8), Thumb Tip (4), and Index Base (5)
            index_tip = hand_landmarks[8]
            thumb_tip = hand_landmarks[4]
            index_base = hand_landmarks[5]

            # 1. CURSOR CONTROL (Map index finger to screen)
            # Active boundary window inside the camera frame to reach screen edges easily
            margin = 120
            active_w = frame_w - (2 * margin)
            active_h = frame_h - (2 * margin)

            raw_x = int(index_tip.x * frame_w)
            raw_y = int(index_tip.y * frame_h)

            # Constrain to the active box limits
            norm_x = max(0, min(1, (raw_x - margin) / active_w))
            norm_y = max(0, min(1, (raw_y - margin) / active_h))

            # Smooth coordinate calculation
            target_x = norm_x * screen_w
            target_y = norm_y * screen_h
            cloc_x = prev_x + (target_x - prev_x) / smooth_value
            cloc_y = prev_y + (target_y - prev_y) / smooth_value

            # Move physical cursor
            pyautogui.moveTo(cloc_x, cloc_y)
            prev_x, prev_y = cloc_x, cloc_y
            gesture = "MOVING CURSOR"

            # 2. CLICK DETECTION (Pinch logic)
            # Calculate distance between thumb tip and index tip in pixels
            t_x, t_y = int(thumb_tip.x * frame_w), int(thumb_tip.y * frame_h)
            i_x, i_y = int(index_tip.x * frame_w), int(index_tip.y * frame_h)
            pinch_dist = math.hypot(i_x - t_x, i_y - t_y)

            # Dynamic threshold based on hand distance from webcam
            # Uses distance from index base to screen to scale the pinch limit
            base_x, base_y = int(index_base.x * frame_w), int(index_base.y * frame_h)
            hand_scale = math.hypot(i_x - base_x, i_y - base_y)
            click_threshold = hand_scale * 0.4  # Adjust 0.4 multiplier if clicking is too hard/easy

            # Perform single click execution
            if pinch_dist < click_threshold:
                gesture = "PINCH DETECTED"
                cv2.circle(frame, (i_x, i_y), 10, (0, 0, 255), -1) # Visual indicator
                
                if not clicked:
                    pyautogui.click()
                    clicked = True # Lock clicking until fingers separate
            else:
                clicked = False # Reset click availability

    # UI Feedback Rendering
    cv2.putText(frame, gesture, (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 3)
    cv2.imshow("HAND TRIGGER AI", frame)

    if cv2.waitKey(1) == 27:
        break

camera.release()
cv2.destroyAllWindows()

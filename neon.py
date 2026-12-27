import cv2
import numpy as np
import mediapipe as mp

# Initialize MediaPipe Hands
mp_solutions = mp.solutions

mp_hands = mp_solutions.hands
hands = mp_hands.Hands(max_num_hands=2, min_detection_confidence=0.7)
mp_draw = mp_solutions.drawing_utils

# Create a blank black canvas for drawing
canvas = np.zeros((480, 640, 3), dtype=np.uint8)
draw_color = (0, 255, 0)  # Bright Neon Green
brush_thickness = 5
previous_points = {}

# Start webcam capture
cap = None
try:
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Could not open webcam. Check camera permissions and device index.")

    while cap.isOpened():
        success, frame = cap.read()
        if not success or frame is None or frame.size == 0:
            print("Error: Could not read frame.")
            break

        # Force uniform dimensions to match the canvas perfectly
        frame = cv2.resize(frame, (640, 480))
        frame = cv2.flip(frame, 1)  # Mirror frame for natural drawing

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = hands.process(rgb_frame)

        current_points = {}
        if result.multi_hand_landmarks and result.multi_handedness:
            for hand_lms, handedness in zip(result.multi_hand_landmarks, result.multi_handedness):
                hand_label = handedness.classification[0].label
                h, w, c = frame.shape

                # Extract fingertip positions and check the drawing gesture.
                index_tip = hand_lms.landmark[8]
                middle_tip = hand_lms.landmark[12]
                cx, cy = int(index_tip.x * w), int(index_tip.y * h)

                # Index finger up and middle finger down: draw.
                if index_tip.y < hand_lms.landmark[6].y and middle_tip.y > hand_lms.landmark[10].y:
                    cv2.circle(frame, (cx, cy), 15, draw_color, cv2.FILLED)
                    previous = previous_points.get(hand_label, (cx, cy))
                    cv2.line(canvas, previous, (cx, cy), draw_color, brush_thickness)
                    current_points[hand_label] = (cx, cy)

        # Forget strokes for absent hands or interrupted gestures.
        previous_points = current_points

        # Processing the canvas overlay (Always runs so window doesn't freeze)
        img_gray = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)
        _, img_inv = cv2.threshold(img_gray, 50, 255, cv2.THRESH_BINARY_INV)
        img_inv = cv2.cvtColor(img_inv, cv2.COLOR_GRAY2BGR)

        # Mask out the background and merge the neon canvas into the webcam frame
        frame = cv2.bitwise_and(frame, img_inv)
        frame = cv2.bitwise_or(frame, canvas)

        # Display window
        cv2.imshow("Air Draw - Press 'c' to clear, 'q' to quit", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q') or key == 27:
            break
        elif key == ord('c'):
            canvas = np.zeros((480, 640, 3), dtype=np.uint8)
            previous_points.clear()
finally:
    if cap is not None:
        cap.release()
    hands.close()
    cv2.destroyAllWindows()

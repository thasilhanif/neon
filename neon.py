import cv2
import numpy as np
import mediapipe as mp

# Initialize MediaPipe Hands
try:
    from mediapipce.python import solutions as mp_solutions
except ModuleNotFoundError:
    mp_solutions = mp.solutions

mp_hands = mp_solutions.hands
hands = mp_hands.Hands(max_num_hands=2, min_detection_confidence=0.7)
mp_draw = mp_solutions.drawing_utils

# Create a blank black canvas for drawing
canvas = np.zeros((480, 640, 3), dtype=np.uint8)
draw_color = (0, 255, 0)  # Bright Neon Green
brush_thickness = 5
prev_x, prev_y = 0, 0

# Start webcam capture
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Error: Could not open webcam.")
    exit(1)

while cap.isOpened():
    success, frame = cap.read()
    if not success:
        print("Error: Could not read frame.")
        break

    # Force uniform dimensions to match the canvas perfectly
    frame = cv2.resize(frame, (640, 480))
    frame = cv2.flip(frame, 1)  # Mirror frame for natural drawing
    
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb_frame)

    if result.multi_hand_landmarks:
        for hand_lms in result.multi_hand_landmarks:
            h, w, c = frame.shape
            
            # Extract Index finger tip (Landmark 8)
            index_tip = hand_lms.landmark[8]
            cx, cy = int(index_tip.x * w), int(index_tip.y * h)

            # Extract Middle finger tip (Landmark 12)
            middle_tip = hand_lms.landmark[12]
            mx, my = int(middle_tip.x * w), int(middle_tip.y * h)

            # Drawing Gesture Condition: 
            # Index finger is UP (y is lower than landmark 6) 
            # AND Middle finger is DOWN (y is higher than landmark 10)
            if index_tip.y < hand_lms.landmark[6].y and middle_tip.y > hand_lms.landmark[10].y:
                cv2.circle(frame, (cx, cy), 15, draw_color, cv2.FILLED)
                
                if prev_x == 0 and prev_y == 0:
                    prev_x, prev_y = cx, cy

                # Draw lines connecting the points on our canvas
                cv2.line(canvas, (prev_x, prev_y), (cx, cy), draw_color, brush_thickness)
                prev_x, prev_y = cx, cy
            else:
                # Reset tracking point if gesture is broken
                prev_x, prev_y = 0, 0
    else:
        # Reset tracking point if no hands are visible
        prev_x, prev_y = 0, 0

    # Processing the canvas overlay (Always runs so window doesn't freeze)
    img_gray = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)
    _, img_inv = cv2.threshold(img_gray, 50, 255, cv2.THRESH_BINARY_INV)
    img_inv = cv2.cvtColor(img_inv, cv2.COLOR_GRAY2BGR)       

    # Mask out the background and merge the neon canvas into the webcam frame
    frame = cv2.bitwise_and(frame, img_inv)
    frame = cv2.bitwise_or(frame, canvas)

    # Display window
    cv2.imshow("Air Draw - Press 'c' to clear, 'q' to quit", frame)
    
    key = cv2.waitKey(1)
    if key == ord('q') or key == 27:
        break
    elif key == ord('c'):
        canvas = np.zeros((480, 640, 3), dtype=np.uint8)
        prev_x, prev_y = 0, 0

cap.release()
hands.close()
cv2.destroyAllWindows()
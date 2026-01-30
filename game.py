import cv2
import mediapipe as mp
import numpy as np
import random
import time
from playsound import playsound
import threading

# --- Sound helper ---
def play_sound(file):
    threading.Thread(target=playsound, args=(file,), daemon=True).start()

cap = cv2.VideoCapture(0)
w, h = 1280, 720
cap.set(3, w)
cap.set(4, h)

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1)
mp_draw = mp.solutions.drawing_utils

bird_img = cv2.imread("bird.png", cv2.IMREAD_UNCHANGED)

NUM_BIRDS = 5
birds = []
for _ in range(NUM_BIRDS):
    size = random.randint(50, 80)
    birds.append({
        "x": random.randint(100, w-100),
        "y": random.randint(100, h-100),
        "vx": random.choice([-6, -4, 4, 6]),
        "vy": random.choice([-6, -4, 4, 6]),
        "size": size
    })

score = 0
GAME_TIME = 30
start_time = time.time()

def draw_png(frame, png, x, y, size):
    png_resized = cv2.resize(png, (size, size))
    h_img, w_img = png_resized.shape[:2]

    if x < 0 or y < 0 or x + w_img > w or y + h_img > h:
        return

    if png_resized.shape[2] == 4:
        alpha = png_resized[:, :, 3] / 255.0
        for c in range(3):
            frame[y:y+h_img, x:x+w_img, c] = (
                alpha * png_resized[:, :, c] +
                (1-alpha) * frame[y:y+h_img, x:x+w_img, c]
            )
    else:
        frame[y:y+h_img, x:x+w_img] = png_resized

while True:
    success, img = cap.read()
    img = cv2.flip(img, 1)
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    elapsed = int(time.time() - start_time)
    remaining = GAME_TIME - elapsed

    if remaining <= 0:
        cv2.putText(img, "GAME OVER", (450, 350),
                    cv2.FONT_HERSHEY_SIMPLEX, 2, (0,0,255), 5)
        cv2.putText(img, f"Final Score: {score}", (470,420),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255,255,255), 3)
        cv2.imshow("Bird Shooting Game", img)
        cv2.waitKey(0)
        break

    ix, iy = -100, -100

    if result.multi_hand_landmarks:
        hand = result.multi_hand_landmarks[0]
        mp_draw.draw_landmarks(img, hand, mp_hands.HAND_CONNECTIONS)
        index = hand.landmark[8]
        ix, iy = int(index.x * w), int(index.y * h)
        cv2.circle(img, (ix, iy), 8, (0, 255, 0), -1)

    for bird in birds:
        bird["x"] += bird["vx"]
        bird["y"] += bird["vy"]

        if bird["x"] < 0 or bird["x"] > w - bird["size"]:
            bird["vx"] *= -1
        if bird["y"] < 0 or bird["y"] > h - bird["size"]:
            bird["vy"] *= -1

        draw_png(img, bird_img, bird["x"], bird["y"], bird["size"])

        # Touch detection
        distance_to_bird = np.sqrt(
            (ix - (bird["x"] + bird["size"]//2))**2 +
            (iy - (bird["y"] + bird["size"]//2))**2
        )

        if distance_to_bird < bird["size"]//2:
            play_sound("gun.mp3")        # gun sound
            play_sound("bird_death.mp3") # bird death sound

            if iy < bird["y"] + bird["size"]//3: # headshot
                score += 2
            else:
                score += 1

            # Reset bird
            bird["x"] = random.randint(100, w-100)
            bird["y"] = random.randint(100, h-100)
            bird["vx"] = random.choice([-6,-4,4,6])
            bird["vy"] = random.choice([-6,-4,4,6])
            bird["size"] = random.randint(50, 80)

    # Display score and timer
    cv2.putText(img, f"Score: {score}", (20,50),
                cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255,255,255), 3)
    cv2.putText(img, f"Time: {remaining}", (w-250,50),
                cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0,255,255),3)

    cv2.imshow("Bird Shooting Game", img)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

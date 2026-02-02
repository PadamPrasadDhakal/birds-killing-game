import cv2
import mediapipe as mp
import numpy as np
import random
import time
import pygame

# ---------------- SOUND ----------------
pygame.mixer.init()
gun_sound = pygame.mixer.Sound("gun.wav")
bird_death_sound = pygame.mixer.Sound("bird_death.wav")

def play_sound(sound):
    sound.play()

# ---------------- CAMERA ----------------
cap = cv2.VideoCapture(0)
W, H = 1280, 720
cap.set(3, W)
cap.set(4, H)

# ---------------- MEDIAPIPE ----------------
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.6,
    min_tracking_confidence=0.6
)
mp_draw = mp.solutions.drawing_utils

# ---------------- BIRD IMAGE ----------------
bird_img = cv2.imread("bird.png", cv2.IMREAD_UNCHANGED)

# ---------------- GAME SETTINGS ----------------
NUM_BIRDS = 6
GAME_TIME = 30

STATE_START = 0
STATE_PLAY = 1
STATE_GAME_OVER = 2
game_state = STATE_START

score = 0
start_time = 0

# ---------------- BIRD SPAWN ----------------
def spawn_bird():
    size = random.randint(50, 90)
    return {
        "x": random.randint(50, W - size - 50),
        "y": random.randint(50, H - size - 50),
        "vx": random.choice([-7, -5, -3, 3, 5, 7]),
        "vy": random.choice([-7, -5, -3, 3, 5, 7]),
        "size": size
    }

birds = [spawn_bird() for _ in range(NUM_BIRDS)]

def start_game():
    global score, start_time, birds, game_state
    score = 0
    start_time = time.time()
    birds = [spawn_bird() for _ in range(NUM_BIRDS)]
    game_state = STATE_PLAY

# ---------------- DRAW BIRD ----------------
def draw_bird(frame, x, y, size):
    fh, fw, _ = frame.shape

    if bird_img is None:
        cv2.circle(frame, (x + size//2, y + size//2), size//2, (0,255,255), -1)
        return

    img = cv2.resize(bird_img, (size, size))
    h, w = img.shape[:2]

    # Calculate the region of interest on the frame
    x1 = max(0, x)
    y1 = max(0, y)
    x2 = min(fw, x + w)
    y2 = min(fh, y + h)

    if x1 >= x2 or y1 >= y2:
        return

    # Crop the corresponding part of the bird image
    img_x1 = x1 - x
    img_y1 = y1 - y
    img_x2 = img_x1 + (x2 - x1)
    img_y2 = img_y1 + (y2 - y1)
    img_crop = img[img_y1:img_y2, img_x1:img_x2]

    # If image has alpha channel
    if img_crop.shape[2] == 4:
        alpha = img_crop[:, :, 3] / 255.0
        for c in range(3):
            frame[y1:y2, x1:x2, c] = (
                alpha * img_crop[:, :, c] +
                (1 - alpha) * frame[y1:y2, x1:x2, c]
            )
    else:  # No alpha channel
        frame[y1:y2, x1:x2] = img_crop


# ---------------- BUTTON ----------------
def draw_button(img, text, x, y, w, h):
    cv2.rectangle(img, (x,y), (x+w,y+h), (50,50,50), -1)
    cv2.rectangle(img, (x,y), (x+w,y+h), (255,255,255), 2)
    cv2.putText(img, text, (x+25,y+45),
                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255,255,255), 3)

def button_clicked(ix, iy, x, y, w, h):
    return x < ix < x+w and y < iy < y+h

# ---------------- MAIN LOOP ----------------
while True:
    success, frame = cap.read()
    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    key = cv2.waitKey(1) & 0xFF

    ix, iy = -100, -100
    if result.multi_hand_landmarks:
        hand = result.multi_hand_landmarks[0]
        index = hand.landmark[8]
        ix, iy = int(index.x * W), int(index.y * H)
        cv2.circle(frame, (ix, iy), 8, (0,255,0), -1)

    # -------- START SCREEN --------
    if game_state == STATE_START:
        cv2.putText(frame, "BIRD SHOOTING GAME", (330,200),
                    cv2.FONT_HERSHEY_SIMPLEX, 2, (0,255,255), 4)
        cv2.putText(frame, "Press S to Start", (470,260),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255,255,255), 3)
        draw_button(frame, "START", 540, 320, 200, 70)

        if key == ord('s') or button_clicked(ix, iy, 540, 320, 200, 70):
            start_game()

    # -------- GAME PLAY --------
    elif game_state == STATE_PLAY:
        remaining = GAME_TIME - int(time.time() - start_time)
        if remaining <= 0:
            game_state = STATE_GAME_OVER

        for i, bird in enumerate(birds):
            bird["x"] += bird["vx"]
            bird["y"] += bird["vy"]

            if bird["x"] <= 0 or bird["x"] + bird["size"] >= W:
                bird["vx"] *= -1
            if bird["y"] <= 0 or bird["y"] + bird["size"] >= H:
                bird["vy"] *= -1

            draw_bird(frame, bird["x"], bird["y"], bird["size"])

            cx = bird["x"] + bird["size"]//2
            cy = bird["y"] + bird["size"]//2
            dist = np.hypot(ix - cx, iy - cy)

            if dist < bird["size"]//2:
                play_sound(gun_sound)
                play_sound(bird_death_sound)
                score += 2 if iy < bird["y"] + bird["size"]*0.3 else 1
                birds[i] = spawn_bird()

        cv2.putText(frame, f"Score: {score}", (20,50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255,255,255), 3)
        cv2.putText(frame, f"Time: {remaining}", (W-250,50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0,255,255), 3)

    # -------- GAME OVER --------
    else:
        cv2.putText(frame, "GAME OVER", (450,250),
                    cv2.FONT_HERSHEY_SIMPLEX, 2.5, (0,0,255), 5)
        cv2.putText(frame, "Press S to Restart", (440,320),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255,255,255), 3)
        draw_button(frame, "RESTART", 520, 380, 240, 70)

        if key == ord('s') or button_clicked(ix, iy, 520, 380, 240, 70):
            start_game()

    cv2.imshow("Bird Shooting Game", frame)

    if key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
pygame.mixer.quit()

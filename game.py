import cv2
import mediapipe as mp
import numpy as np
import random
import time
import pygame

# ---------- CONFIG ----------
SCREEN_W, SCREEN_H = 1280, 720
GAME_TIME = 60
BIRD_COUNT = 6

# ---------- SOUND ----------
pygame.mixer.init()
gun_sound = pygame.mixer.Sound("gun.mp3")
death_sound = pygame.mixer.Sound("bird_death.mp3")

# ---------- MEDIAPIPE ----------
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1)
mp_draw = mp.solutions.drawing_utils

# ---------- CAMERA ----------
cap = cv2.VideoCapture(0)
cap.set(3, SCREEN_W)
cap.set(4, SCREEN_H)

# ---------- LOAD BIRD ----------
bird_img = cv2.imread("bird.png", cv2.IMREAD_UNCHANGED)

def draw_bird(frame, x, y, size):
  if bird_img is None:
    cv2.circle(frame, (x, y), size // 2, (0, 255, 255), -1)
    return

  img = cv2.resize(bird_img, (size, size))
  h, w = img.shape[:2]

  if img.shape[2] == 3:
    frame[y:y+h, x:x+w] = img
    return

  alpha = img[:, :, 3] / 255.0
  for c in range(3):
    frame[y:y+h, x:x+w, c] = (
      alpha * img[:, :, c] +
      (1 - alpha) * frame[y:y+h, x:x+w, c]
    )

def new_bird():
  return {
    "x": random.randint(100, SCREEN_W-100),
    "y": random.randint(100, SCREEN_H-200),
    "size": random.randint(60, 120),
    "speed": random.choice([2, 3, 4, 5]),
    "alive": True
  }

def draw_button(img, text, x, y, w, h):
  cv2.rectangle(img, (x,y), (x+w,y+h), (50,50,50), -1)
  cv2.putText(img, text, (x+20,y+40),
              cv2.FONT_HERSHEY_SIMPLEX, 1, (255,255,255), 2)

# ---------- GAME STATE ----------
birds = []
score = 0
start_time = None
game_started = False
game_over = False

# ---------- MAIN LOOP ----------
while True:
  ret, frame = cap.read()
  if not ret:
    break

  frame = cv2.flip(frame, 1)
  h, w, _ = frame.shape

  if not game_started:
    draw_button(frame, "START", 540, 300, 200, 70)
    cv2.imshow("Bird Game", frame)

    if cv2.waitKey(1) & 0xFF == ord("s"):
      birds = [new_bird() for _ in range(BIRD_COUNT)]
      score = 0
      start_time = time.time()
      game_started = True
      game_over = False
    continue

  elapsed = int(time.time() - start_time)
  remaining = GAME_TIME - elapsed

  if remaining <= 0:
    game_over = True

  rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
  result = hands.process(rgb)

  finger_x, finger_y = None, None

  if result.multi_hand_landmarks:
    hand = result.multi_hand_landmarks[0]
    lm = hand.landmark[8]  # index finger tip
    finger_x = int(lm.x * w)
    finger_y = int(lm.y * h)
    cv2.circle(frame, (finger_x, finger_y), 10, (0,0,255), -1)

  for bird in birds:
    if not bird["alive"]:
      continue

    bird["x"] += bird["speed"]
    if bird["x"] > SCREEN_W:
      bird["x"] = -bird["size"]

    draw_bird(frame, bird["x"], bird["y"], bird["size"])

    if finger_x:
      cx = bird["x"] + bird["size"]//2
      cy = bird["y"] + bird["size"]//2
      dist = np.hypot(finger_x-cx, finger_y-cy)

      if dist < bird["size"]//2:
        bird["alive"] = False
        gun_sound.play()
        death_sound.play()
        score += 10

        # headshot bonus
        if finger_y < bird["y"] + bird["size"]//3:
          score += 10

  # UI
  cv2.putText(frame, f"Score: {score}", (20,40),
              cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)
  cv2.putText(frame, f"Time: {remaining}", (20,80),
              cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,255), 2)

  if game_over:
    draw_button(frame, "RESTART", 520, 300, 240, 70)
    cv2.putText(frame, "GAME OVER", (500,250),
                cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0,0,255), 3)
    if cv2.waitKey(1) & 0xFF == ord("r"):
      game_started = False

  cv2.imshow("Bird Game", frame)
  if cv2.waitKey(1) & 0xFF == 27:
    break

cap.release()
cv2.destroyAllWindows()

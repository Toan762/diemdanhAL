import cv2 as cv
import easyocr
import re
import difflib

# ===== LOAD VIDEO =====
cap = cv.VideoCapture("plate2.mp4")

if not cap.isOpened():
    print("❌ Không mở được video!")
    exit()

# ===== OCR =====
reader = easyocr.Reader(["en"], gpu=False)

# ===== FPS =====
fps = cap.get(cv.CAP_PROP_FPS)
if fps == 0:
    fps = 25
delay = int(1000 / fps)

# ===== LƯU BIỂN SỐ =====
counted_plates = set()

def is_similar(a, b):
    return difflib.SequenceMatcher(None, a, b).ratio() > 0.8

print("🎥 Đang chạy...")

while True:
    ret, img = cap.read()
    if not ret:
        print("✅ Hết video")
        break

    # ===== XỬ LÝ ẢNH =====
    gray = cv.cvtColor(img, cv.COLOR_BGR2GRAY)
    gray = cv.GaussianBlur(gray, (5,5), 0)

    _, binary = cv.threshold(gray, 128, 255, cv.THRESH_BINARY + cv.THRESH_OTSU)

    clean_img = cv.fastNlMeansDenoising(binary, h=10)

    edges = cv.Canny(clean_img, 50, 150)

    kernel = cv.getStructuringElement(cv.MORPH_RECT, (3,3))
    closed = cv.morphologyEx(edges, cv.MORPH_CLOSE, kernel)

    contours, _ = cv.findContours(closed.copy(), cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)

    plates = []
    img_size = img.shape[0] * img.shape[1]

    # ===== TÌM VÙNG BIỂN SỐ =====
    for cnt in contours:
        x, y, w, h = cv.boundingRect(cnt)

        aspect_ratio = w / h
        area_ratio = (w * h) / img_size

        if (1.2 < aspect_ratio < 6.0) and (0.005 < area_ratio < 0.5):
            plates.append((x, y, w, h))

    # ===== OCR =====
    best_text = ""
    best_conf = 0
    best_box = None

    for (x,y,w,h) in plates:
        plate = img[y:y+h, x:x+w]

        if plate.size == 0:
            continue

        plate
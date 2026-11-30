import cv2
import numpy as np
import tkinter as tk
from tkinter import filedialog
from ultralytics import YOLO

SOROK_SZAMA = 9
OSZLOPOK_SZAMA = 2

JARMU_OSZTALYOK = {
    2: "Auto",
    3: "Motor",
    5: "Busz",
    7: "Teherauto"
}

parkolohelyek = []
huzas_folyamatban = False
kezdo_x, kezdo_y = -1, -1
aktualis_x, aktualis_y = -1, -1


def kep_valasztasa():
    root = tk.Tk()
    root.withdraw()
    utvonal = filedialog.askopenfilename(
        title="Valassz ki egy kepet a parkolorol!",
        filetypes=[("Kepek", "*.jpg *.jpeg *.png *.bmp *.webp")]
    )
    root.destroy()
    return utvonal


def eger_esemeny(event, x, y, flags, param):
    global huzas_folyamatban, kezdo_x, kezdo_y, aktualis_x, aktualis_y, parkolohelyek

    if event == cv2.EVENT_LBUTTONDOWN:
        huzas_folyamatban = True
        kezdo_x, kezdo_y = x, y
        aktualis_x, aktualis_y = x, y

    elif event == cv2.EVENT_MOUSEMOVE:
        if huzas_folyamatban:
            aktualis_x, aktualis_y = x, y

    elif event == cv2.EVENT_LBUTTONUP:
        huzas_folyamatban = False
        x1, x2 = min(kezdo_x, x), max(kezdo_x, x)
        y1, y2 = min(kezdo_y, y), max(kezdo_y, y)

        if (x2 - x1) > 20 and (y2 - y1) > 20:
            szelesseg = (x2 - x1) / OSZLOPOK_SZAMA
            magassag = (y2 - y1) / SOROK_SZAMA
            for r in range(SOROK_SZAMA):
                for c in range(OSZLOPOK_SZAMA):
                    hx1 = int(x1 + c * szelesseg)
                    hy1 = int(y1 + r * magassag)
                    hx2 = int(x1 + (c + 1) * szelesseg)
                    hy2 = int(y1 + (r + 1) * magassag)
                    parkolohelyek.append((hx1, hy1, hx2, hy2))

    elif event == cv2.EVENT_RBUTTONDOWN:
        if len(parkolohelyek) >= SOROK_SZAMA * OSZLOPOK_SZAMA:
            del parkolohelyek[-(SOROK_SZAMA * OSZLOPOK_SZAMA):]


def helyek_kijelolese(kep):
    global parkolohelyek
    parkolohelyek = []

    ablak_nev = "1. Lepes: Huzd a 9x2-es racsot a feher vonalakra!"
    cv2.namedWindow(ablak_nev)
    cv2.setMouseCallback(ablak_nev, eger_esemeny)

    while True:
        masolat = kep.copy()

        for (x1, y1, x2, y2) in parkolohelyek:
            cv2.rectangle(masolat, (x1, y1), (x2, y2), (255, 180, 0), 1)

        if huzas_folyamatban:
            x1, x2 = min(kezdo_x, aktualis_x), max(kezdo_x, aktualis_x)
            y1, y2 = min(kezdo_y, aktualis_y), max(kezdo_y, aktualis_y)
            cv2.rectangle(masolat, (x1, y1), (x2, y2), (0, 255, 255), 2)
            if (x2 - x1) > 10 and (y2 - y1) > 10:
                for r in range(1, SOROK_SZAMA):
                    ry = int(y1 + r * (y2 - y1) / SOROK_SZAMA)
                    cv2.line(masolat, (x1, ry), (x2, ry), (0, 255, 255), 1)
                cx = int((x1 + x2) / 2)
                cv2.line(masolat, (cx, y1), (cx, y2), (0, 255, 255), 1)

        h = masolat.shape[0]
        cv2.rectangle(masolat, (10, h - 38), (680, h - 8), (20, 20, 20), -1)
        cv2.putText(masolat, f"Kijelolve: {len(parkolohelyek)} hely | Inditas: 'S' vagy SPACE | Torles: 'C'",
                    (20, h - 17), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)

        cv2.imshow(ablak_nev, masolat)
        billentyu = cv2.waitKey(1) & 0xFF

        if billentyu in [ord('s'), ord('S'), 32]:
            break
        elif billentyu in [ord('c'), ord('C')]:
            parkolohelyek.clear()
        elif billentyu == 27:
            parkolohelyek.clear()
            break

    cv2.destroyAllWindows()
    return parkolohelyek

def parkolo_elemzes():
    kep_utvonal = kep_valasztasa()
    if not kep_utvonal:
        return

    kep = cv2.imread(kep_utvonal)
    if kep is None:
        print("Hiba: A kép nem nyitható meg!")
        return

    kijelolt_helyek = helyek_kijelolese(kep)
    if not kijelolt_helyek:
        print("Nem jelöltél ki egyetlen parkolószakaszt sem.")
        return

    print("Elemzés folyamatban...")
    modell = YOLO("yolov8n.pt")
    eredmenyek = modell(kep, imgsz=1280, conf=0.18)[0]


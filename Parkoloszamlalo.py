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

    felismert_jarmuvek = []
    for box in eredmenyek.boxes:
        osztaly_id = int(box.cls[0])
        if osztaly_id in JARMU_OSZTALYOK:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            kozep_x = int((x1 + x2) / 2)
            kozep_y = int((y1 + y2) / 2)
            felismert_jarmuvek.append((kozep_x, kozep_y, JARMU_OSZTALYOK[osztaly_id]))

    # Lab színtér + tiszta aszfalt referencia
    lab = cv2.cvtColor(kep, cv2.COLOR_BGR2Lab).astype(np.float32)
    aszfalt_lab = np.median(lab.reshape(-1, 3), axis=0)

    # Az egész képre kiszámoljuk az aszfalttól eltérő pixelek maszkját,
    # majd MORFOLÓGIAI NYITÁSSAL (erode -> dilate) eltüntetjük a vékony vízjeleket ("alamy") és felfestéseket!
    szin_tavolsag = np.linalg.norm(lab - aszfalt_lab, axis=2)
    nyers_maszk = (szin_tavolsag > 34).astype(np.uint8) * 255

    # A 7x7-es kernel minden vékony vonalat (vízjel betűi, piktogramok) eltüntet,
    # de a tömör autókarosszériát érintetlenül hagyja!
    vizjel_szuro = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    tiszta_jarmu_maszk = cv2.morphologyEx(nyers_maszk, cv2.MORPH_OPEN, vizjel_szuro)

    ures_db = 0
    foglalt_db = 0

    for (hx1, hy1, hx2, hy2) in kijelolt_helyek:
        foglalo_jarmu = None

        # 1. YOLOv8 ellenőrzés
        mx = int((hx2 - hx1) * 0.18)
        my = int((hy2 - hy1) * 0.18)
        for (jx, jy, j_nev) in felismert_jarmuvek:
            if (hx1 + mx) <= jx <= (hx2 - mx) and (hy1 + my) <= jy <= (hy2 - my):
                foglalo_jarmu = j_nev
                break

        # 2. Vízjelmentesített tömör járműmaszk vizsgálata a hely belső magjában
        if foglalo_jarmu is None:
            margo_x = int((hx2 - hx1) * 0.22)
            margo_y = int((hy2 - hy1) * 0.22)
            mag_maszk = tiszta_jarmu_maszk[hy1 + margo_y:hy2 - margo_y, hx1 + margo_x:hx2 - margo_x]

            if mag_maszk.size > 0:
                tomor_arany = np.mean(mag_maszk > 0)
                if tomor_arany > 0.28:
                    foglalo_jarmu = "Auto"

        if foglalo_jarmu:
            foglalt_db += 1
            szin = (0, 0, 255)
            felirat = foglalo_jarmu
        else:
            ures_db += 1
            szin = (0, 255, 0)
            felirat = "Ures"

        cv2.rectangle(kep, (hx1, hy1), (hx2, hy2), szin, 2)
        cv2.putText(kep, felirat, (hx1 + 4, hy1 + 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, szin, 1)

    osszes_db = ures_db + foglalt_db
    osszegzes = f"Osszes hely: {osszes_db} | Ures: {ures_db} | Foglalt: {foglalt_db}"

    h = kep.shape[0]
    cv2.rectangle(kep, (10, h - 42), (560, h - 8), (20, 20, 20), -1)
    cv2.putText(kep, osszegzes, (20, h - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (255, 255, 255), 2)

    print("\n--- EREDMÉNY ---")
    print(osszegzes)

    cv2.imshow("2. Lepes: Eredmeny (Kilepes: barmelyik gomb)", kep)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    parkolo_elemzes()


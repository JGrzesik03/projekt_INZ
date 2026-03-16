import cv2
import numpy as np
from fileHelper import save_img_with_ts_2

def process(image):

    original, reference_square, forging_contour, cleaned = process_image_alt(np.array(image))
    if original is None:
        return

    result = original.copy()
    display_ratio = 0.5

    #obiekt ref
    if reference_square is not None:
        cnt, (x, y, w, h) = reference_square
        cv2.drawContours(result, [cnt], -1, (0, 255, 0), 2)
        cv2.rectangle(result, (x, y), (x + w, y + h), (0, 255, 0), 2)
        cv2.putText(result, f"1 cm x 1 cm (ref)", (x, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        print("Znaleziono kwadrat referencyjny")
    else:
        print("Nie znaleziono kwadratu referencyjnego!")

    #odkuwka
    if forging_contour is not None:
        x, y, w, h = cv2.boundingRect(forging_contour)
        cv2.drawContours(result, [forging_contour], -1, (255, 0, 0), 2)
        cv2.rectangle(result, (x, y), (x + w, y + h), (0, 0, 255), 2)

        if reference_square is not None:
            ref_w = reference_square[1][2]
            scale = 1.0 / ref_w
            width_cm = min(w, h) * scale
            height_cm = max(w,h) * scale


            cv2.putText(result, f"Odkuwka: {width_cm:.3f} cm x {height_cm:.3f} cm",
                        (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)

            print("----------------------")
            print(f"Odkuwka w pikselach: {w} x {h}")
            print(f"Odkuwka w centymetrach: {width_cm:.3f} x {height_cm:.3f} cm")
            print(f"Skala: 1 cm = {ref_w} pikseli")
        else:
            cv2.putText(result, "Odkuwka", (x, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
            print(f"Odkuwka w pikselach: {w} x {h} (brak skali referencyjnej)")
    else:
        print("Nie znaleziono odkuwki")
    print("----------------------\n")

    save_img_with_ts_2(result, 'FINAL')

    cv2.imshow("Binaryzacja", resize_with_aspect_ratio(cleaned, width=int(original.shape[1] * display_ratio)))
    cv2.imshow("Wynik", resize_with_aspect_ratio(result, width=int(original.shape[1] * display_ratio)))
    cv2.waitKey(0)
    cv2.destroyAllWindows()

def resize_with_aspect_ratio(image, width=None, height=None, inter=cv2.INTER_AREA):
    dim = None
    (h, w) = image.shape[:2]

    if width is None and height is None:
        return image
    if width is None:
        r = height / float(h)
        dim = (int(w * r), height)
    else:
        r = width / float(w)
        dim = (width, int(h * r))

    resized = cv2.resize(image, dim, interpolation=inter)
    return resized

def process_image_alt(original):
    gray = cv2.cvtColor(original, cv2.COLOR_BGR2GRAY)

    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    kernel = np.ones((3, 3), np.uint8)
    cleaned = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel, iterations=2)

    contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)

    reference_square = None
    forging_contour = None
    square_candidates = []

    for cnt in contours:
        epsilon = 0.02 * cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, epsilon, True)

        x, y, w, h = cv2.boundingRect(cnt)
        aspect_ratio = float(w) / h

        if len(approx) == 4 and 0.9 <= aspect_ratio <= 1.1:
            square_candidates.append((cnt, (x, y, w, h)))

    if square_candidates:
        reference_square = min(square_candidates, key=lambda item: cv2.contourArea(item[0]))

    for cnt in contours:
        if reference_square is not None and np.array_equal(cnt, reference_square[0]):
            continue
        if forging_contour is None or cv2.contourArea(cnt) > cv2.contourArea(forging_contour):
            forging_contour = cnt

    return original, reference_square, forging_contour, cleaned

#funkcja wizualizująca wyniki - do main
def process_final_1(image):

        original, reference_square, forging_contour, cleaned = process_image_alt_1(np.array(image))

        if original is None:
            return

        result = original.copy()
        display_ratio = 0.5

        ref_w = None
        if reference_square is not None:
            cnt, (x, y, w, h),_ = reference_square
            cv2.drawContours(result, [cnt], -1, (0, 255, 0), 2)
            cv2.rectangle(result, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.putText(result, "10 mm x 10 mm (ref)", (x, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
            ref_w = w
            print("Znaleziono kwadrat referencyjny")

        else:
            print("Nie znaleziono kwadratu referencyjnego!")

        if forging_contour is not None:

            cv2.drawContours(result, [forging_contour], -1, (255, 0, 0), 2)

            rect = cv2.minAreaRect(forging_contour)
            box = cv2.boxPoints(rect)
            box = box.astype(int)

            cv2.drawContours(result, [box], 0, (0, 0, 255), 2)

            rot_w, rot_h = rect[1]
            cx, cy = map(int, rect[0])

            if ref_w and ref_w > 0:
                scale = 10.0 / ref_w
                width_mm = min(rot_w, rot_h) * scale
                height_mm = max(rot_w, rot_h) * scale

                cv2.putText(result,
                            f"Odkuwka: {width_mm:.3f} mm x {height_mm:.3f} mm",
                            (cx - 80, cy - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

                print(f"Odkuwka (minAreaRect) w px: {rot_w:.2f} x {rot_h:.2f}")
                print(f"Odkuwka w mm: {width_mm:.3f} x {height_mm:.3f}")

        else:
            print("Nie znaleziono odkuwki.")

        save_img_with_ts_2(result, 'FINAL')

        # Podgląd
        cv2.imshow("Binaryzacja", resize_with_aspect_ratio(cleaned, width=int(original.shape[1] * display_ratio)))
        cv2.imshow("Wynik", resize_with_aspect_ratio(result, width=int(original.shape[1] * display_ratio)))
        cv2.waitKey(0)
        cv2.destroyAllWindows()


# funkcja zwracająca wyniki - do testów
def process_test_final_11(image):

        width_mm = -1
        height_mm = -1

        try:
            original, reference_square, forging_contour, cleaned = process_image_alt_1(np.array(image))

            if original is None:
                return -1, -1

            result = original.copy()

            if reference_square is None:
                print("❌ Brak kwadratu referencyjnego")
                save_img_with_ts_2(result, "FINAL")
                return -1, -1

            cnt, (x, y, w, h),_ = reference_square
            ref_w = w
            cv2.drawContours(result, [cnt], -1, (0, 255, 0), 2)

            if forging_contour is None:
                print("❌ Nie znaleziono odkuwki")
                save_img_with_ts_2(result, "FINAL")
                return -1, -1

            cv2.drawContours(result, [forging_contour], -1, (255, 0, 0), 2)

            rect = cv2.minAreaRect(forging_contour)
            box = cv2.boxPoints(rect)
            box = box.astype(int)

            cv2.drawContours(result, [box], 0, (0, 0, 255), 2)

            rot_w, rot_h = rect[1]
            cx, cy = map(int, rect[0])

            scale = 10.0 / ref_w
            width_mm = min(rot_w, rot_h) * scale
            height_mm = max(rot_w, rot_h) * scale

            cv2.putText(result,
                        f"{width_mm:.3f} mm x {height_mm:.3f} mm",
                        (cx - 80, cy - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

            save_img_with_ts_2(result, "FINAL")

            print(f"W: {width_mm}, h: {height_mm}")

            return width_mm, height_mm

        except Exception as e:
            print(f"❌ Błąd w process_test_final(): {e}")
            return -1, -1


def process_test_final_1(image):

    width_mm = -1
    height_mm = -1

    try:
        print(">>> DEBUG process_test_final_1: wejściowy obraz:")
        try:
            print(" shape:", image.shape, " dtype:", image.dtype, " min/max:", image.min(), image.max())
        except Exception as _:
            print(" (nie udało się odczytać shape/dtype)")

        original, reference_square, forging_contour, cleaned = process_image_alt_1(np.array(image))

        try:
            save_img_with_ts_2(original, "DBG_ORIG")
            save_img_with_ts_2(cleaned, "DBG_CLEANED")
        except Exception as e:
            print("Nie udało się zapisać obrazów debug:", e)

        if original is None:
            print("original is None")
            return -1, -1

        result = original.copy()

        if reference_square is None:
            print("Brak kwadratu referencyjnego")
            save_img_with_ts_2(result, "FINAL")
            return -1, -1

        try:
            cnt, bbox, *rest = reference_square
            x, y, w, h = bbox
        except Exception:
            cnt, (x, y, w, h) = reference_square

        ref_w = w
        cv2.drawContours(result, [cnt], -1, (0, 255, 0), 2)

        try:
            ref_area = cv2.contourArea(cnt)
        except Exception:
            ref_area = None
        print(f">>> DEBUG ref: ref_w(px)={ref_w}, ref_h(px)={h}, ref_area(px)={ref_area}, bbox=({x},{y},{w},{h})")

        if forging_contour is None:
            print("❌ Nie znaleziono odkuwki")
            save_img_with_ts_2(result, "FINAL")
            return -1, -1

        cv2.drawContours(result, [forging_contour], -1, (255, 0, 0), 2)

        rect = cv2.minAreaRect(forging_contour)
        box = cv2.boxPoints(rect)
        box = box.astype(int)

        cv2.drawContours(result, [box], 0, (0, 0, 255), 2)

        rot_w, rot_h = rect[1]
        cx, cy = map(int, rect[0])

        try:
            forging_area = cv2.contourArea(forging_contour)
        except Exception:
            forging_area = None
        print(f">>> DEBUG forging: rot_w(px)={rot_w:.3f}, rot_h(px)={rot_h:.3f}, forging_area(px)={forging_area}")

        if ref_w is None or ref_w <= 2:
            print(f" Nieprawidłowa szerokość referencji ref_w={ref_w} (px). Zrzucam obraz i przerywam.")
            save_img_with_ts_2(result, "FINAL_BAD_REF")
            return -1, -1

        scale = 10.0 / float(ref_w)
        width_mm = min(rot_w, rot_h) * scale
        height_mm = max(rot_w, rot_h) * scale

        print(f">>> DEBUG scale = 10.0 / ref_w -> {scale:.6f}")
        print(f">>> DEBUG wynik px -> mm: width_mm = {width_mm:.6f}, height_mm = {height_mm:.6f}")

        cv2.putText(result,
                    f"{width_mm:.3f} mm x {height_mm:.3f} mm",
                    (cx - 80, cy - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

        try:
            save_img_with_ts_2(result, "DBG_RESULT")
            save_img_with_ts_2(result, "FINAL")
        except Exception as e:
            print("Nie udało się zapisać DBG_RESULT:", e)

        print(f"W: {width_mm}, h: {height_mm}")

        return width_mm, height_mm

    except Exception as e:
        print(f" Błąd w process_test_final(): {e}")
        return -1, -1

#---------------------------------------------------------------------------------------

#wersja process_image_alt_1 dla odkuwek
def process_image_alt_1(original):
    gray = cv2.cvtColor(original, cv2.COLOR_BGR2GRAY)

    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)


    kernel = np.ones((3, 3), np.uint8)
    cleaned = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel, iterations=2)

    contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)

    reference_square = None
    forging_contour = None
    square_candidates = []

    for cnt in contours:
        epsilon = 0.02 * cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, epsilon, True)

        x, y, w, h = cv2.boundingRect(cnt)
        aspect_ratio = w / float(h)

        if len(approx) == 4 and 0.85 <= aspect_ratio <= 1.15:
            square_candidates.append((cnt, (x, y, w, h), aspect_ratio))

    for cnt in contours:
        if forging_contour is None or cv2.contourArea(cnt) > cv2.contourArea(forging_contour):
            forging_contour = cnt

    if square_candidates and forging_contour is not None:

        M_f = cv2.moments(forging_contour)
        if M_f["m00"] != 0:
            fx = int(M_f["m10"] / M_f["m00"])
            fy = int(M_f["m01"] / M_f["m00"])
            forging_center = np.array([fx, fy])
        else:
            forging_center = np.array([0, 0])

        def rank_square(item):
            cnt, (x, y, w, h), ratio = item

            area = w * h
            square_center = np.array([x + w/2, y + h/2])
            dist = np.linalg.norm(forging_center - square_center)
            squareness = abs(1 - ratio)

            return (
                dist,               # priorytet 1 — najbliżej odkuwki
                squareness,         # priorytet 2 — najbardziej kwadratowy
                -area                # priorytet 3 — najmniejszy
            )

        reference_square = min(square_candidates, key=rank_square)

    return original, reference_square, forging_contour, cleaned


#----------------------------------------------------------------

'''
#wersja process_image_alt_1 dla testów kwadratu
def process_image_alt_1(original):
    gray = cv2.cvtColor(original, cv2.COLOR_BGR2GRAY)

    # automatyczny threshold
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    # oczyszczenie szumu
    kernel = np.ones((3, 3), np.uint8)
    cleaned = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel, iterations=2)

    # znajdowanie konturów
    contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)

    reference_square = None
    forging_contour = None
    square_candidates = []

    # 1. Zbieramy wszystkie kwadraty
    for cnt in contours:
        epsilon = 0.02 * cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, epsilon, True)
        x, y, w, h = cv2.boundingRect(cnt)
        aspect_ratio = w / float(h)

        if len(approx) == 4 and 0.85 <= aspect_ratio <= 1.15:
            square_candidates.append((cnt, (x, y, w, h)))

    # 2. Wybieramy najmniejszy kwadrat jako referencję
    if square_candidates:
        reference_square = min(square_candidates, key=lambda item: cv2.contourArea(item[0]))

    # 3. Odkuwka = największy kontur, który nie jest referencją
    for cnt in contours:
        if reference_square is not None and np.array_equal(cnt, reference_square[0]):
            continue
        if forging_contour is None or cv2.contourArea(cnt) > cv2.contourArea(forging_contour):
            forging_contour = cnt

    return original, reference_square, forging_contour, cleaned
'''


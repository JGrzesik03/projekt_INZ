import cv2
import numpy as np

#do analizy odkuwek - bananów

def analyze_top_view(image_np):

    try:
        gray = cv2.cvtColor(image_np, cv2.COLOR_BGR2GRAY)
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        kernel = np.ones((3, 3), np.uint8)
        cleaned = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel, iterations=2)
        contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        if not contours:
            return None, -1, -1

        forging_contour = max(contours, key=cv2.contourArea)

        reference_square = None
        square_candidates = []

        for cnt in contours:
            if np.array_equal(cnt, forging_contour):
                continue

            epsilon = 0.02 * cv2.arcLength(cnt, True)
            approx = cv2.approxPolyDP(cnt, epsilon, True)
            x, y, w, h = cv2.boundingRect(cnt)
            aspect_ratio = float(w) / h

            if len(approx) == 4 and 0.85 <= aspect_ratio <= 1.15:
                square_candidates.append((cnt, (x, y, w, h)))

        if square_candidates:
            reference_square = min(square_candidates, key=lambda item: cv2.contourArea(item[0]))

        result = image_np.copy()
        ref_w = None

        if reference_square is not None:
            cnt, (x, y, w, h) = reference_square
            cv2.drawContours(result, [cnt], -1, (0, 255, 0), 2)
            cv2.rectangle(result, (x, y), (x + w, y + h), (0, 255, 0), 2)
            ref_w = w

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

                min_y = np.min(box[:, 1])

                text_y = max(20, min_y - 20)

                mean_x = int(np.mean(box[:, 0]))

                text = f"{height_mm:.2f} x {width_mm:.2f} mm"

                font_scale = 0.8
                font_thickness = 2

                (text_width, text_height), baseline = cv2.getTextSize(
                    text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, font_thickness
                )

                text_x = mean_x - text_width // 2

                # Narysuj tekst
                #cv2.putText(result, text,
                #            (text_x, text_y),
                #            cv2.FONT_HERSHEY_SIMPLEX,
                #            font_scale,
                #           (0, 0, 255),
                #            font_thickness)

                return result, width_mm, height_mm

        return result, -1, -1

    except Exception as e:
        print(f"Błąd analizy widoku od góry: {e}")
        return None, -1, -1

def analyze_side_view(image_np):

    try:
        gray = cv2.cvtColor(image_np, cv2.COLOR_BGR2GRAY)
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        kernel = np.ones((3, 3), np.uint8)
        cleaned = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel, iterations=2)
        contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        if not contours:
            return None, -1, -1

        forging_contour = max(contours, key=cv2.contourArea)
        contour_points = forging_contour.reshape(-1, 2)

        reference_square = None
        square_candidates = []
        ref_w = None

        for cnt in contours:
            if np.array_equal(cnt, forging_contour):
                continue

            epsilon = 0.02 * cv2.arcLength(cnt, True)
            approx = cv2.approxPolyDP(cnt, epsilon, True)
            x, y, w, h = cv2.boundingRect(cnt)
            aspect_ratio = float(w) / h

            if len(approx) == 4 and 0.85 <= aspect_ratio <= 1.15:
                square_candidates.append((cnt, (x, y, w, h)))

        if square_candidates:
            reference_square = min(square_candidates, key=lambda item: cv2.contourArea(item[0]))
            cnt, (x, y, w, h) = reference_square
            ref_w = w

        result = image_np.copy()

        if reference_square is not None:
            cnt, (x, y, w, h) = reference_square
            cv2.drawContours(result, [cnt], -1, (0, 255, 0), 2)
            cv2.rectangle(result, (x, y), (x + w, y + h), (0, 255, 0), 2)
            #cv2.putText(result, "10 mm x 10 mm (ref)", (x, y - 10),
            #            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

        rect = cv2.minAreaRect(forging_contour)
        box = cv2.boxPoints(rect)
        box = box.astype(int)

        center, (width, height), angle = rect

        box_sorted = sorted(box, key=lambda p: p[0])
        left_points = sorted(box_sorted[:2], key=lambda p: p[1])
        right_points = sorted(box_sorted[2:], key=lambda p: p[1], reverse=True)
        ordered_box = np.array([left_points[0], left_points[1], right_points[0], right_points[1]])

        edges_list = [
            (ordered_box[0], ordered_box[1]),
            (ordered_box[1], ordered_box[2]),
            (ordered_box[2], ordered_box[3]),
            (ordered_box[3], ordered_box[0])
        ]

        edge_lengths = []
        for i, (p1, p2) in enumerate(edges_list):
            length = np.sqrt((p2[0] - p1[0]) ** 2 + (p2[1] - p1[1]) ** 2)
            edge_lengths.append((i, length, p1, p2))

        longest_edge = max(edge_lengths, key=lambda x: x[1])
        edge_idx, edge_len, p1, p2 = longest_edge

        mid_point = ((p1[0] + p2[0]) // 2, (p1[1] + p2[1]) // 2)

        edge_vector = np.array([p2[0] - p1[0], p2[1] - p1[1]])
        edge_vector = edge_vector / np.linalg.norm(edge_vector)

        perpendicular_vector = np.array([-edge_vector[1], edge_vector[0]])

        cv2.drawContours(result, [forging_contour], -1, (255, 0, 0), 2)
        #cv2.drawContours(result, [ordered_box], 0, (0, 0, 255), 2)

        h, w = result.shape[:2]
        line_length = max(h, w) * 2

        pt1_perp = (
            int(mid_point[0] - perpendicular_vector[0] * line_length),
            int(mid_point[1] - perpendicular_vector[1] * line_length)
        )
        pt2_perp = (
            int(mid_point[0] + perpendicular_vector[0] * line_length),
            int(mid_point[1] + perpendicular_vector[1] * line_length)
        )

        #cv2.line(result, pt1_perp, pt2_perp, (0, 255, 255), 2)  # Żółta linia

        best_center = None
        best_radius = None
        best_fit_score = 0

        # Parametry przeszukiwania
        search_range = min(150, int(min(h, w) * 0.4))
        search_steps = 60
        radius_steps = 20

        print(f"Szukanie najlepszego środka na żółtej linii (zakres: ±{search_range}px)...")

        for t in np.linspace(-search_range, search_range, search_steps):
            test_center = (
                int(mid_point[0] + perpendicular_vector[0] * t),
                int(mid_point[1] + perpendicular_vector[1] * t)
            )

            distances = np.sqrt(
                (contour_points[:, 0] - test_center[0]) ** 2 +
                (contour_points[:, 1] - test_center[1]) ** 2
            )

            min_dist, max_dist = np.min(distances), np.max(distances)

            hist_bins = 100
            hist, bin_edges = np.histogram(distances, bins=hist_bins, range=(min_dist, max_dist))

            for i in range(1, len(hist) - 1):
                if hist[i] > hist[i - 1] and hist[i] > hist[i + 1] and hist[i] > 10:
                    r = (bin_edges[i] + bin_edges[i + 1]) / 2

                    tolerance = max(5, r * 0.05)  # Tolerancja 5% promienia
                    points_on_circle = np.sum(np.abs(distances - r) < tolerance)

                    normalized_fit = points_on_circle / (2 * np.pi * r) if r > 0 else 0

                    cluster_bonus = hist[i] / len(contour_points)

                    total_score = normalized_fit * 0.7 + cluster_bonus * 0.3

                    if total_score > best_fit_score and points_on_circle > 20:
                        best_fit_score = total_score
                        best_center = test_center
                        best_radius = r

        if best_center is None or best_radius is None or best_fit_score < 0.1:
            print("Nie znaleziono dobrego środka, używam środka długiej krawędzi")
            best_center = mid_point

            distances = np.sqrt(
                (contour_points[:, 0] - best_center[0]) ** 2 +
                (contour_points[:, 1] - best_center[1]) ** 2
            )

            hist, bin_edges = np.histogram(distances, bins=50)
            max_idx = np.argmax(hist)
            best_radius = (bin_edges[max_idx] + bin_edges[max_idx + 1]) / 2

        print(f"Znaleziono środek: {best_center}, promień: {best_radius:.1f}px, fit: {best_fit_score:.3f}")

        distances = np.sqrt(
            (contour_points[:, 0] - best_center[0]) ** 2 +
            (contour_points[:, 1] - best_center[1]) ** 2
        )

        hist_bins = 200
        hist, bin_edges = np.histogram(distances, bins=hist_bins)

        local_maxima = []
        for i in range(2, len(hist) - 2):
            if (hist[i] > hist[i - 2] and hist[i] > hist[i - 1] and
                    hist[i] > hist[i + 1] and hist[i] > hist[i + 2] and
                    hist[i] > 5):
                r = (bin_edges[i] + bin_edges[i + 1]) / 2
                local_maxima.append((r, hist[i], i))

        local_maxima.sort(key=lambda x: x[1], reverse=True)

        candidate_radii = []
        for r, count, idx in local_maxima:
            if len(candidate_radii) == 0:
                candidate_radii.append((r, count))
            else:
                too_close = any(abs(r - existing_r) < max(r * 0.1, 10) for existing_r, _ in candidate_radii)
                if not too_close:
                    candidate_radii.append((r, count))

            if len(candidate_radii) >= 2:
                break

        if len(candidate_radii) >= 2:
            R_outer_px = max(candidate_radii[0][0], candidate_radii[1][0])
            R_inner_px = min(candidate_radii[0][0], candidate_radii[1][0])
            print(f"Znaleziono 2 promienie: R_outer={R_outer_px:.1f}px, R_inner={R_inner_px:.1f}px")
        else:
            print(f"Znaleziono tylko {len(candidate_radii)} promień/ienie, używam heurystyki")

            if len(candidate_radii) == 1:
                r_main = candidate_radii[0][0]

                R_outer_px = r_main
                R_inner_px = r_main * 0.8
            else:
                R_outer_px = np.percentile(distances, 95)  # 95 percentyl
                R_inner_px = np.percentile(distances, 70)  # 70 percentyl

        if R_inner_px > R_outer_px:
            R_inner_px, R_outer_px = R_outer_px, R_inner_px

        # Dopasowanie promieni do rzeczywistych punktów konturu
        tolerance_outer = max(8, R_outer_px * 0.03)
        points_on_outer = np.sum(np.abs(distances - R_outer_px) < tolerance_outer)
        outer_fit_score = points_on_outer / (2 * np.pi * R_outer_px) if R_outer_px > 0 else 0

        tolerance_inner = max(8, R_inner_px * 0.03)
        points_on_inner = np.sum(np.abs(distances - R_inner_px) < tolerance_inner)
        inner_fit_score = points_on_inner / (2 * np.pi * R_inner_px) if R_inner_px > 0 else 0

        print(f"R_outer: {R_outer_px:.1f}px, {points_on_outer} punktów, fit: {outer_fit_score:.3f}")
        print(f"R_inner: {R_inner_px:.1f}px, {points_on_inner} punktów, fit: {inner_fit_score:.3f}")

        R_outer_mm = -1
        R_inner_mm = -1
        if ref_w and ref_w > 0:
            scale = 10.0 / ref_w
            R_outer_mm = R_outer_px * scale
            R_inner_mm = R_inner_px * scale

        cv2.circle(result, best_center, int(R_outer_px), (0, 0, 255), 3)
        cv2.circle(result, best_center, 5, (0, 0, 255), -1)

        cv2.circle(result, best_center, int(R_inner_px), (0, 255, 0), 3)
        cv2.circle(result, best_center, 5, (0, 255, 0), -1)

        cv2.line(result, best_center,
                 (best_center[0] + int(R_outer_px), best_center[1]),
                 (0, 0, 255), 2)
        cv2.line(result, best_center,
                 (best_center[0] + int(R_inner_px), best_center[1]),
                 (0, 255, 0), 2)

        # Rysowanie punktu środkowego na żółtej linii
        #cv2.circle(result, best_center, 3, (0, 255, 255), -1)

        A, B = perpendicular_vector
        C = -(A * mid_point[0] + B * mid_point[1])
        distance_to_line = abs(A * best_center[0] + B * best_center[1] + C) / np.sqrt(A ** 2 + B ** 2)

        if distance_to_line > 5:
            print(f"UWAGA: Środek jest {distance_to_line:.1f}px od żółtej linii!")

        #if ref_w and ref_w > 0:
        #    cv2.putText(result, f"R_ou: {R_outer_mm:.3f} mm",
        #                (best_center[0]+30, best_center[1] - 50), #było +30, -50
        #                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,0, 255), 2)

        #    cv2.putText(result, f"R_in: {R_inner_mm:.3f} mm",
        #                (best_center[0]+30, best_center[1] - 30), #było +30, -30
        #                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        return result, R_outer_mm, R_inner_mm

    except Exception as e:
        print(f"Błąd analizy widoku bocznego: {e}")
        import traceback
        traceback.print_exc()
        return None, -1, -1
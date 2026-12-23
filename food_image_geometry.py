"""Bounded colour-guided fragment geometry from the actual uploaded photo.

This refines visible positions only. It never supplies food names, nutrition,
hidden ingredients or metric depth. Similar-coloured ingredients are left to
the vision model because colour alone cannot separate them reliably.
"""
import base64
import io
import re

from PIL import Image


def refine_photo_fragments(analysis, image_url):
    try:
        import cv2
        import numpy as np
    except ImportError:
        return
    parts = [part for part in analysis.get('components', []) if not part.get('inferred') and
             (part.get('visual') or {}).get('cut') in ('dice', 'chunk', 'slice', 'strip', 'minced', 'leaf', 'floret', 'ring', 'segment') and
             re.fullmatch(r'#[0-9a-fA-F]{6}', (part.get('visual') or {}).get('color') or '')]
    if len(parts) < 2:
        return
    try:
        photo = Image.open(io.BytesIO(base64.b64decode(image_url.split(',', 1)[-1]))).convert('RGB')
        photo.thumbnail((640, 640))
        rgb = np.asarray(photo)
    except (ValueError, OSError):
        return
    height, width = rgb.shape[:2]
    smooth = cv2.bilateralFilter(rgb, 7, 24, 5)
    lab = cv2.cvtColor(smooth.astype(np.float32) / 255, cv2.COLOR_RGB2LAB)
    colors = np.array([[int(part['visual']['color'][i:i+2], 16) for i in (1, 3, 5)] for part in parts], dtype=np.float32)
    palette = cv2.cvtColor(colors[None, :, :] / 255, cv2.COLOR_RGB2LAB)[0]
    metric = np.array([.22, 1, 1], dtype=np.float32)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    palette_hsv = cv2.cvtColor(colors.astype(np.uint8)[None, :, :], cv2.COLOR_RGB2HSV)[0].astype(float)
    saturated_hues = hsv[:, :, 0][(hsv[:, :, 1] > 80) & (hsv[:, :, 2] > 65)]
    histogram = np.bincount(saturated_hues, minlength=180).astype(float)
    histogram = sum(np.roll(histogram, offset) for offset in range(-3, 4))
    for tone in palette_hsv:
        if tone[1] <= 70 or histogram.max() == 0:
            continue
        delta = np.abs(np.arange(180)-tone[0])
        delta = np.minimum(delta, 180-delta)
        weighted = histogram * np.exp(-(delta/23)**2)
        weighted[delta > 28] = 0
        if weighted.max() > 0:
            tone[0] = weighted.argmax()
    distances = np.linalg.norm((lab[:, :, None, :] - palette[None, None, :, :]) * metric, axis=3)
    # Hue remains stable across dark cooked edges and bright oily highlights;
    # low-saturation ingredients use Lab instead because their hue is unstable.
    for index, tone in enumerate(palette_hsv):
        if tone[1] > 70:
            delta = np.abs(hsv[:, :, 0].astype(float) - tone[0])
            hue = np.minimum(delta, 180-delta)
            distances[:, :, index] = hue * 1.7 + np.abs(hsv[:, :, 1].astype(float)-tone[1]) * .035
            distances[:, :, index][hsv[:, :, 1] < 45] = 100
        else:
            distances[:, :, index][hsv[:, :, 1] > 115] = 100
    labels = distances.argmin(axis=2)
    valid = ~((hsv[:, :, 1] < 25) & (hsv[:, :, 2] > 195))
    # Bound neutral plate/background pixels by the hull of the coloured meal.
    coloured = ((hsv[:, :, 1] > 75) & (hsv[:, :, 2] > 45)).astype(np.uint8)
    contours, _ = cv2.findContours(coloured, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    significant = [c for c in contours if cv2.contourArea(c) > width*height*.002]
    if significant:
        hull_mask = np.zeros((height, width), np.uint8)
        cv2.fillConvexPoly(hull_mask, cv2.convexHull(np.concatenate(significant)), 1)
        valid &= hull_mask.astype(bool)
    container = (analysis.get('model_scene') or {}).get('container_region')
    if isinstance(container, list) and len(container) == 4:
        x, y, w, h = container
        yy, xx = np.mgrid[:height, :width]
        valid &= (xx >= x * width) & (xx <= (x+w) * width) & (yy >= y * height) & (yy <= (y+h) * height)
    scene = analysis.get('model_scene') or {}
    for key, allowed in (('food_regions', True), ('non_food_regions', False)):
        polygons = scene.get(key)
        if not isinstance(polygons,list):
            continue
        contours = [np.array([[round(x*width),round(y*height)] for x,y in polygon], dtype=np.int32)
                    for polygon in polygons if isinstance(polygon,list) and len(polygon)>=3]
        if not contours:
            continue
        region_mask = np.zeros((height,width),np.uint8)
        cv2.fillPoly(region_mask,contours,1)
        valid &= region_mask.astype(bool) if allowed else ~region_mask.astype(bool)
    min_area = max(18, width * height * .00032)
    kernel = np.ones((3, 3), np.uint8)
    refined = 0
    for index, part in enumerate(parts):
        other = [np.linalg.norm((palette[index] - tone) * metric) for j, tone in enumerate(palette) if j != index]
        if other and min(other) < 14:
            continue
        mask = ((labels == index) & (distances[:, :, index] < 24) & valid).astype(np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        distance = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
        window = max(7, int(min(width, height) * .035) | 1)
        peaks = ((distance >= cv2.dilate(distance, np.ones((window, window), np.uint8)) - .01) &
                 (distance >= max(2.2, min(width, height) * .008))).astype(np.uint8)
        _, markers = cv2.connectedComponents(peaks)
        if markers.max() < 2:
            continue
        if markers.max() > 96:
            scores = np.bincount(markers.ravel(), weights=distance.ravel())
            strongest = np.argsort(scores[1:])[-96:] + 1
            remap = np.zeros(len(scores), dtype=np.int32)
            remap[strongest] = np.arange(1, len(strongest)+1)
            markers = remap[markers]
            peaks = (markers > 0).astype(np.uint8)
        # Fixed background marker; each interior maximum seeds one visible fragment.
        markers = markers.astype(np.int32) + 1
        markers[(mask == 1) & (peaks == 0)] = 0
        cv2.watershed(smooth, markers)
        fragments = []
        for label in range(2, int(markers.max())+1):
            segment = ((markers == label) & (mask == 1)).astype(np.uint8)
            contours, _ = cv2.findContours(segment, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for contour in contours:
                area = cv2.contourArea(contour)
                if area < min_area:
                    continue
                x, y, w, h = cv2.boundingRect(contour)
                if w < width * .008 or h < height * .008 or w > width * .45 or h > height * .5:
                    continue
                # Axis-aligned footprints retain exact photo alignment. The 3D
                # material carries the median observed colour, without photo textures.
                pixels = rgb[(segment == 1)]
                median = np.median(pixels, axis=0)
                hull = cv2.convexHull(contour)
                perimeter = cv2.arcLength(hull, True)
                outline = cv2.approxPolyDP(hull, perimeter * .012, True).reshape(-1, 2)
                if len(outline) > 16:
                    outline = cv2.approxPolyDP(hull, perimeter * .025, True).reshape(-1, 2)
                details = {'color': '#' + ''.join(f'{int(channel):02x}' for channel in median),
                           'contour': [[round(float(u)/width, 5), round(float(v)/height, 5)] for u, v in outline[:16]]}
                fragments.append((area, [round(x/width, 5), round(y/height, 5),
                    round(w/width, 5), round(h/height, 5), 0], median, details))
        fragments.sort(reverse=True, key=lambda row: row[0])
        fragments = fragments[:32]
        old = part['visual'].get('pieces') or []
        if len(fragments) < max(4, len(old)+2):
            continue
        pieces = [row[1] for row in fragments]
        left, top = min(p[0] for p in pieces), min(p[1] for p in pieces)
        right, bottom = max(p[0]+p[2] for p in pieces), max(p[1]+p[3] for p in pieces)
        color = np.median([row[2] for row in fragments], axis=0).astype(int)
        part['visual'].update(pieces=pieces, region=[left, top, right-left, bottom-top],
                              fragment_details=[row[3] for row in fragments],
                              color='#' + ''.join(f'{channel:02x}' for channel in color),
                              geometry_source='photo_color_segmentation')
        refined += 1
    if refined:
        analysis['geometry_notice'] = '小块位置结合视觉识别与照片颜色区域估计；相同颜色、粘连及遮挡部分可能存在误分，非精确三维扫描。'

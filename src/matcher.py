import cv2
import numpy as np


def _ensure_uint8(img):
    if img.dtype == np.uint8:
        return img
    img_min, img_max = float(img.min()), float(img.max())
    if img_max > img_min:
        return ((img - img_min) / (img_max - img_min) * 255.0).astype(np.uint8)
    return np.zeros(img.shape, dtype=np.uint8)


def _select_distributed_points(candidates, max_count=12, min_dist_px=60.0):
    """Greedily pick the strongest matches spaced apart across the image."""
    ordered = sorted(candidates, key=lambda c: c["distance"])
    selected = []
    min_d2 = min_dist_px * min_dist_px
    for cand in ordered:
        if len(selected) >= max_count:
            break
        if all((cand["x"] - s["x"]) ** 2 + (cand["y"] - s["y"]) ** 2 >= min_d2 for s in selected):
            selected.append(cand)
    if len(selected) < max_count:
        for cand in ordered:
            if len(selected) >= max_count:
                break
            if cand not in selected:
                selected.append(cand)
    return selected


def extract_and_match_features(
    ref_img,
    src_img,
    ref_mask=None,
    src_mask=None,
    max_features=1500,
    max_dim=1024,
    ratio_thresh=0.75,
    ransac_thresh=4.0,
):
    """SIFT + FLANN + Lowe's ratio + RANSAC homography with optional downscaling for speed."""
    ref_8u = _ensure_uint8(ref_img)
    src_8u = _ensure_uint8(src_img)

    rh, rw = ref_8u.shape[:2]
    sh, sw = src_8u.shape[:2]
    s_ref = min(1.0, max_dim / float(max(rh, rw, 1)))
    s_src = min(1.0, max_dim / float(max(sh, sw, 1)))

    if s_ref < 1.0:
        new_rw, new_rh = max(16, int(round(rw * s_ref))), max(16, int(round(rh * s_ref)))
        ref_w = cv2.resize(ref_8u, (new_rw, new_rh), interpolation=cv2.INTER_AREA)
        rm_w = cv2.resize(ref_mask, (new_rw, new_rh), interpolation=cv2.INTER_NEAREST) if ref_mask is not None else None
    else:
        ref_w, rm_w = ref_8u, ref_mask

    if s_src < 1.0:
        new_sw, new_sh = max(16, int(round(sw * s_src))), max(16, int(round(sh * s_src)))
        src_w = cv2.resize(src_8u, (new_sw, new_sh), interpolation=cv2.INTER_AREA)
        sm_w = cv2.resize(src_mask, (new_sw, new_sh), interpolation=cv2.INTER_NEAREST) if src_mask is not None else None
    else:
        src_w, sm_w = src_8u, src_mask

    sift = cv2.SIFT_create(nfeatures=max_features)
    kp_ref, des_ref = sift.detectAndCompute(ref_w, rm_w)
    kp_src, des_src = sift.detectAndCompute(src_w, sm_w)

    if des_ref is None or des_src is None or len(kp_ref) < 4 or len(kp_src) < 4:
        return kp_ref or [], kp_src or [], [], None, {
            "keypoints_ref": len(kp_ref) if kp_ref else 0,
            "keypoints_src": len(kp_src) if kp_src else 0,
            "good_matches": 0,
            "inliers": 0,
            "inlier_ratio": 0.0,
            "rmse_px": None,
            "scale_ref": s_ref,
        }

    flann = cv2.FlannBasedMatcher(dict(algorithm=1, trees=5), dict(checks=50))
    try:
        matches = flann.knnMatch(des_ref, des_src, k=2)
    except cv2.error:
        return kp_ref, kp_src, [], None, {
            "keypoints_ref": len(kp_ref),
            "keypoints_src": len(kp_src),
            "good_matches": 0,
            "inliers": 0,
            "inlier_ratio": 0.0,
            "rmse_px": None,
            "scale_ref": s_ref,
        }

    good_matches = []
    for pair in matches:
        if len(pair) == 2 and pair[0].distance < ratio_thresh * pair[1].distance:
            good_matches.append(pair[0])

    if len(good_matches) < 4:
        return kp_ref, kp_src, [], None, {
            "keypoints_ref": len(kp_ref),
            "keypoints_src": len(kp_src),
            "good_matches": len(good_matches),
            "inliers": 0,
            "inlier_ratio": 0.0,
            "rmse_px": None,
            "scale_ref": s_ref,
        }

    ref_pts = np.float32([kp_ref[m.queryIdx].pt for m in good_matches]).reshape(-1, 1, 2)
    src_pts = np.float32([kp_src[m.trainIdx].pt for m in good_matches]).reshape(-1, 1, 2)

    H, mask = cv2.findHomography(src_pts, ref_pts, cv2.RANSAC, ransac_thresh)
    if H is None or mask is None:
        return kp_ref, kp_src, [], None, {
            "keypoints_ref": len(kp_ref),
            "keypoints_src": len(kp_src),
            "good_matches": len(good_matches),
            "inliers": 0,
            "inlier_ratio": 0.0,
            "rmse_px": None,
            "scale_ref": s_ref,
        }

    inlier_mask = mask.ravel().astype(bool)
    inliers = [good_matches[i] for i, keep in enumerate(inlier_mask) if keep]

    rmse_px = None
    if inliers:
        in_ref = np.float32([kp_ref[m.queryIdx].pt for m in inliers]).reshape(-1, 1, 2)
        in_src = np.float32([kp_src[m.trainIdx].pt for m in inliers]).reshape(-1, 1, 2)
        proj = cv2.perspectiveTransform(in_src, H)
        errs = np.linalg.norm((proj - in_ref).reshape(-1, 2), axis=1) / s_ref
        rmse_px = round(float(np.sqrt(np.mean(errs ** 2))), 3)

    metrics = {
        "keypoints_ref": int(len(kp_ref)),
        "keypoints_src": int(len(kp_src)),
        "good_matches": int(len(good_matches)),
        "inliers": int(len(inliers)),
        "inlier_ratio": round(float(len(inliers)) / float(len(good_matches)), 4),
        "rmse_px": rmse_px,
        "scale_ref": s_ref,
    }
    return kp_ref, kp_src, inliers, H, metrics


def run_synthetic_verification(
    img_8u,
    valid_mask=None,
    angle_deg=5.0,
    scale=1.1,
    max_features=1500,
    max_pins=12,
):
    """Run SIFT/RANSAC against a rotated/scaled copy of the tile as a geometric consistency check."""
    h, w = img_8u.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle=angle_deg, scale=scale)
    src_8u = cv2.warpAffine(img_8u, M, (w, h), flags=cv2.INTER_LINEAR, borderValue=0)

    rm = (valid_mask.astype(np.uint8) * 255) if valid_mask is not None else None
    sm = cv2.warpAffine(rm, M, (w, h), flags=cv2.INTER_NEAREST, borderValue=0) if rm is not None else None

    kp_ref, _, inliers, H, metrics = extract_and_match_features(
        img_8u, src_8u, ref_mask=rm, src_mask=sm, max_features=max_features
    )
    s_ref = metrics.pop("scale_ref", 1.0)

    candidates = []
    if H is not None and inliers:
        for m in inliers:
            px, py = kp_ref[m.queryIdx].pt
            candidates.append({
                "x": float(px / s_ref),
                "y": float(py / s_ref),
                "distance": round(float(m.distance), 2),
            })

    min_dist = max(25.0, min(h, w) / 10.0)
    sample_points = _select_distributed_points(candidates, max_count=max_pins, min_dist_px=min_dist)

    return {
        "mode": "synthetic_robustness",
        "description": f"SIFT/RANSAC consistency against a {angle_deg}° rotated, {scale}x scaled warp of the tile.",
        "angle_deg": float(angle_deg),
        "scale": float(scale),
        "homography_found": H is not None,
        **metrics,
        "sample_points": sample_points,
    }

import cv2
import numpy as np
import pytest

from balloon_locator.balloon_detector import detect_balloons, parse_hsv_ranges

RED = parse_hsv_ranges([0, 120, 70, 10, 255, 255, 170, 120, 70, 180, 255, 255])


def _sky(w=640, h=480):
    img = np.zeros((h, w, 3), np.uint8)
    img[:] = (200, 140, 60)    # BGR 하늘색
    return img


def test_finds_red_circle_center_and_diameter():
    img = _sky()
    cv2.circle(img, (320, 200), 20, (0, 0, 220), -1)
    dets = detect_balloons(img, RED)
    assert len(dets) == 1
    d = dets[0]
    assert abs(d.cx - 320) < 1.5 and abs(d.cy - 200) < 1.5 and abs(d.diameter_px - 40) < 3


def test_rejects_elongated_shape_and_small_noise():
    img = _sky()
    cv2.rectangle(img, (100, 100), (260, 120), (0, 0, 220), -1)    # 가늘고 긴 빨강
    cv2.circle(img, (400, 300), 2, (0, 0, 220), -1)                # 너무 작음
    assert detect_balloons(img, RED) == []


def test_scale_keeps_original_coordinates():
    img = _sky(1280, 720)
    cv2.circle(img, (900, 400), 30, (0, 0, 220), -1)
    d = detect_balloons(img, RED, scale=0.5)[0]
    assert abs(d.cx - 900) < 3 and abs(d.diameter_px - 60) < 5


def test_hsv_parse_validation():
    import pytest
    with pytest.raises(ValueError):
        parse_hsv_ranges([1, 2, 3])


def test_small_balloon_ranging_uses_original_pixels_not_resize_area():
    # About 45px is the 30cm sphere in the 40m simulated telephoto camera.
    img=_sky(1280,960)
    cv2.circle(img,(640,480),22,(0,0,220),-1)
    full=detect_balloons(img,RED,scale=1.)[0]
    reduced=detect_balloons(img,RED,scale=.5)[0]
    assert abs(full.diameter_px-44.)<.8
    assert abs(reduced.diameter_px-full.diameter_px)<.15


def test_clipped_balloon_is_not_accepted_for_known_size_range():
    img=_sky()
    cv2.circle(img,(3,200),20,(0,0,220),-1)
    assert detect_balloons(img,RED)==[]


def test_partly_occluded_half_balloon_does_not_supply_range():
    img=_sky()
    cv2.circle(img,(320,200),20,(0,0,220),-1)
    img[180:221,320:341]=(200,140,60)
    assert detect_balloons(img,RED)==[]


def test_subpixel_scaled_image_returns_no_detection_instead_of_crashing():
    img = _sky()
    cv2.circle(img, (320, 200), 20, (0, 0, 220), -1)
    # Both scales are permitted, but resize rounds at least one dimension to 0.
    for scale in (.001, .0001):
        assert detect_balloons(img, RED, scale=scale) == []


@pytest.mark.parametrize('corner_radius', [0, 10, 20])
@pytest.mark.parametrize('angle', [0, 30, 45])
def test_rejects_red_square_silhouettes_even_with_rounded_corners(corner_radius, angle):
    # HSV/circularity/fill alone accept these non-balloon objects.
    mask = np.zeros((240, 320), np.uint8)
    cv2.rectangle(mask, (120+corner_radius, 80), (200-corner_radius, 160), 255, -1)
    cv2.rectangle(mask, (120, 80+corner_radius), (200, 160-corner_radius), 255, -1)
    for x in (120+corner_radius, 200-corner_radius):
        for y in (80+corner_radius, 160-corner_radius):
            cv2.circle(mask, (x, y), corner_radius, 255, -1)
    mask = cv2.warpAffine(mask, cv2.getRotationMatrix2D((160, 120), angle, 1),
                          (320, 240), flags=cv2.INTER_NEAREST)
    image = _sky(320, 240)
    image[mask != 0] = (0, 0, 220)
    assert detect_balloons(image, RED) == []


def test_rejects_red_triangle():
    image = _sky(320, 240)
    cv2.fillPoly(image, [np.array([(160, 70), (100, 174), (220, 174)])], (0, 0, 220))
    assert detect_balloons(image, RED) == []


@pytest.mark.parametrize('radius', [3, 4, 5, 6, 8, 10, 20])
def test_ellipse_shape_filter_preserves_pixelated_small_circles(radius):
    image = _sky(320, 240)
    cv2.circle(image, (160, 120), radius, (0, 0, 220), -1)
    detections = detect_balloons(image, RED)
    assert len(detections) == 1
    assert abs(detections[0].diameter_px - 2*radius) < 1


@pytest.mark.parametrize('angle', [0, 30, 60, 90])
@pytest.mark.parametrize('hue,value', [(0, 220), (179, 220), (0, 90)])
def test_ellipse_shape_filter_preserves_red_wrap_dim_and_highlight(angle, hue, value):
    image = _sky(320, 240)
    color = tuple(int(v) for v in cv2.cvtColor(
        np.uint8([[[hue, 220, value]]]), cv2.COLOR_HSV2BGR)[0, 0])
    cv2.ellipse(image, (160, 120), (40, 34), angle, 0, 360, color, -1)
    # A white reflection makes a hole in the color mask, not a cut silhouette.
    cv2.circle(image, (150, 110), 6, (255, 255, 255), -1)
    detections = detect_balloons(image, RED, scale=.5)
    assert len(detections) == 1
    assert abs(detections[0].cx - 160) < 1
    assert abs(detections[0].cy - 120) < 1


@pytest.mark.parametrize('scale', [1., .5])
@pytest.mark.parametrize('radius,thickness', [(12, 4), (48, 16), (48, 2)])
def test_hollow_red_rings_do_not_supply_known_size_range(radius, thickness, scale):
    image = np.full((240, 320, 3), 150, np.uint8)
    cv2.circle(image, (160, 120), radius, (0, 0, 255), thickness)
    assert detect_balloons(image, RED, min_diameter_px=24., scale=scale) == []


@pytest.mark.parametrize('scale', [1., .5])
@pytest.mark.parametrize('radius', [12, 48])
def test_red_fill_check_preserves_disc_geometry_with_small_highlight(radius, scale):
    image = np.full((240, 320, 3), 150, np.uint8)
    cv2.circle(image, (160, 120), radius, (0, 0, 255), -1)
    plain = detect_balloons(image, RED, scale=scale)
    assert len(plain) == 1
    cv2.circle(image, (160-radius//3, 120-radius//3), max(1, radius//5),
               (255, 255, 255), -1)
    highlighted = detect_balloons(image, RED, scale=scale)
    assert len(highlighted) == 1
    assert (highlighted[0].cx, highlighted[0].cy, highlighted[0].diameter_px,
            highlighted[0].bbox) == (plain[0].cx, plain[0].cy, plain[0].diameter_px,
                                    plain[0].bbox)
    assert abs(plain[0].diameter_px - 2*radius) < 1

import cv2
import numpy as np

from dr.preprocess import GRAHAM_BACKGROUND, graham_normalize, preprocess_image, retina_crop_params


def synthetic_fundus(h=600, w=800, r=260, clip_top=0):
    img = np.zeros((h, w, 3), np.uint8)
    cv2.circle(img, (w // 2, h // 2), r, (180, 90, 40), -1)
    cv2.circle(img, (w // 2 + 50, h // 2), 6, (90, 20, 10), -1)  # a "lesion"
    if clip_top:
        img[:clip_top] = 0
    return img


def test_crop_is_square_and_centred():
    p = retina_crop_params(synthetic_fundus())
    assert p.y1 - p.y0 == p.x1 - p.x0 == p.side == 521


def test_clipped_retina_padded_to_square():
    p = retina_crop_params(synthetic_fundus(clip_top=120))
    assert p.side == p.x1 - p.x0 and p.pad_top > 0


def test_graham_background_and_shape():
    out, _ = preprocess_image(synthetic_fundus(), 384, True, {})
    assert out.shape == (384, 384, 3)
    assert (out[0, 0] == GRAHAM_BACKGROUND).all()
    # flat retina interior maps to ~128 (local average removed); the lesion stands out
    assert abs(int(out[192, 150, 0]) - 128) < 10
    assert np.abs(out.astype(int) - 128).max() > 100


def test_no_graham_keeps_colours():
    out, _ = preprocess_image(synthetic_fundus(), 224, False, {})
    assert out.shape == (224, 224, 3) and tuple(out[112, 60]) == (180, 90, 40)


def test_mask_follows_image_crop():
    img = synthetic_fundus()
    mask = np.zeros(img.shape[:2], np.float32)
    cv2.circle(mask, (450, 300), 6, 1.0, -1)
    _, p = preprocess_image(img, 512, True, {})
    m = p.apply(mask, 512) > 0
    ys, xs = np.where(m)
    assert abs(xs.mean() - 256 - 50 * 512 / 521) < 3 and abs(ys.mean() - 256) < 3

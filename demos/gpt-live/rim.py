import numpy as np
import flight


def measure(rgb):
    """Fit the known rim in a 640×480 frame from the calibrated right webcam."""

    az, el = np.radians([195, -45])
    f = np.array([np.cos(az) * np.cos(el), np.sin(az) * np.cos(el), np.sin(el)])
    right = np.array([np.sin(az), -np.cos(az), 0])
    up = np.cross(right, f)
    eye = np.array([0.04, 0.069, 0.135]) - 0.55 * f
    focal = 240 / np.tan(np.radians(61) / 2)
    angle = np.arange(96) * np.pi / 48
    ring = np.array([37 * np.cos(angle), 37 * np.sin(angle), np.zeros(96)]).T

    def fit(xs, ys):
        centers = np.stack([xs, ys, np.full_like(xs, 51)], axis=1)
        vec = (centers[:, None, :] + ring) * 0.001 - eye
        z = vec @ f
        x = (320 + focal * (vec @ right) / z).astype(int)
        y = (240 - focal * (vec @ up) / z).astype(int)
        score = rgb[y, x].mean((1, 2))
        i = score.argmax()
        return xs[i], ys[i], score[i]

    x, y, _ = fit(*[s.ravel() for s in np.mgrid[-70:165:2, 165:250:2]])
    x, y, score = fit(*[s.ravel() for s in np.mgrid[x - 5 : x + 6, y - 5 : y + 6]])

    if score < 225 or not np.any(
        (rgb[:, :, 1].astype(float) - rgb[:, :, 0] > 35) & (rgb[:, :, 2] > 80)
    ):
        return None
    dx = x - 1000 * flight.PAN_AXIS_X
    return dict(
        outside_mm=round(float(np.hypot(dx, y) - flight.ARC_RADIUS * 1000), 1),
        pan_deg=round(float(np.degrees(np.arctan2(dx, y) - flight.NOMINAL_PHASE)), 1),
    )

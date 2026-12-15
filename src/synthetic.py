"""Генерація синтетичних зображень поверхні металу з дефектами (6 класів)."""
import numpy as np
from scipy import ndimage as ndi

CLASSES = ["normal", "scratch", "crack", "inclusion", "pitting", "patches"]

RENDER = 128   # малюємо у 2 рази більшим і зменшуємо (згладжування)
OUT = 64       # підсумкова роздільність


# фон
def background(rng):
    S = RENDER
    base = rng.uniform(95, 165)
    img = np.full((S, S), base, dtype=np.float64)

    # багатомасштабний шум (зернистість металу)
    for sigma, amp in [(0.8, 4), (2.5, 5), (8, 7), (22, 9)]:
        n = ndi.gaussian_filter(rng.normal(size=(S, S)), sigma)
        n /= n.std() + 1e-9
        img += n * amp * rng.uniform(0.4, 1.2)

    # «шліфування» - анізотропні смуги вздовж напрямку прокатки
    roll_angle = rng.uniform(-25, 25) + rng.choice([0, 90])
    big = S + 64
    streak = ndi.gaussian_filter(rng.normal(size=(big, big)), (0.6, rng.uniform(8, 25)))
    streak = ndi.rotate(streak, roll_angle, reshape=False, mode="reflect", order=1)
    streak = streak[32:32 + S, 32:32 + S]
    streak /= streak.std() + 1e-9
    img += streak * rng.uniform(2, 9)

    # нерівномірне освітлення: градієнт + віньєтування
    yy, xx = np.mgrid[0:S, 0:S] / (S - 1) - 0.5
    ang = rng.uniform(0, 2 * np.pi)
    img += (np.cos(ang) * xx + np.sin(ang) * yy) * rng.uniform(0, 40)
    img -= (xx ** 2 + yy ** 2) * rng.uniform(0, 45)
    return img, roll_angle


# примітиви масок
def splat_curve(pts, width, S=RENDER):
    """Растеризує ламану (N,2) у м'яку маску з товщиною width."""
    m = np.zeros((S, S))
    seg = []
    for a, b in zip(pts[:-1], pts[1:]):
        n = int(np.ceil(np.hypot(*(b - a)) * 2)) + 1
        seg.append(a + (b - a) * np.linspace(0, 1, n)[:, None])
    p = np.concatenate(seg)
    p = p[(p[:, 0] >= 0) & (p[:, 0] < S) & (p[:, 1] >= 0) & (p[:, 1] < S)]
    if len(p) == 0:
        return m
    m[p[:, 1].astype(int), p[:, 0].astype(int)] = 1.0
    m = ndi.gaussian_filter(m, width)
    return m / (m.max() + 1e-9)


def ellipse(cx, cy, a, b, theta, S=RENDER, soft=1.0):
    yy, xx = np.mgrid[0:S, 0:S]
    x, y = xx - cx, yy - cy
    c, s = np.cos(theta), np.sin(theta)
    u, v = (c * x + s * y) / a, (-s * x + c * y) / b
    r = np.sqrt(u ** 2 + v ** 2)
    return np.clip((1.0 - r) * max(a, b) / soft, 0, 1)


# дефекти
def d_scratch(rng, roll):
    S, m = RENDER, np.zeros((RENDER, RENDER))
    n = int(rng.integers(1, 4))
    for _ in range(n):
        L = rng.uniform(45, 130)
        th = np.deg2rad(rng.uniform(0, 180))
        c = rng.uniform(25, S - 25, 2)
        d = np.array([np.cos(th), np.sin(th)])
        nrm = np.array([-d[1], d[0]])
        t = np.linspace(-0.5, 0.5, 30)
        bend = rng.uniform(-8, 8)
        pts = c + np.outer(t * L, d) + np.outer(bend * (1 - (2 * t) ** 2), nrm)
        m = np.maximum(m, splat_curve(pts, rng.uniform(0.7, 1.6)))
    sign = rng.choice([1, -1], p=[0.6, 0.4])  # подряпини частіше світлі (відблиск)
    return m, sign, n


def d_crack(rng, roll):
    S, m = RENDER, np.zeros((RENDER, RENDER))

    def walk(p, ang, steps):
        pts = [p.copy()]
        for _ in range(steps):
            ang += rng.normal(0, 0.45)
            p = p + rng.uniform(2.5, 4.5) * np.array([np.cos(ang), np.sin(ang)])
            pts.append(p.copy())
        return np.array(pts), ang

    start = rng.uniform(25, S - 25, 2)
    main, _ = walk(start, rng.uniform(0, 2 * np.pi), int(rng.integers(15, 35)))
    m = np.maximum(m, splat_curve(main, rng.uniform(0.8, 1.3)))
    nb = int(rng.integers(1, 4))
    for _ in range(nb):
        p0 = main[rng.integers(len(main))]
        br, _ = walk(p0, rng.uniform(0, 2 * np.pi), int(rng.integers(5, 14)))
        m = np.maximum(m, 0.8 * splat_curve(br, rng.uniform(0.5, 0.9)))
    return m, -1, 1 + nb


def d_inclusion(rng, roll):
    S, m = RENDER, np.zeros((RENDER, RENDER))
    n = int(rng.integers(1, 5))
    th = np.deg2rad(roll) + rng.normal(0, 0.15)  # витягнуті вздовж прокатки
    for _ in range(n):
        cx, cy = rng.uniform(15, S - 15, 2)
        a, b = rng.uniform(7, 24), rng.uniform(1.8, 4.5)
        m = np.maximum(m, ellipse(cx, cy, a, b, th + rng.normal(0, 0.1), soft=2.0))
    m = ndi.gaussian_filter(m, 0.8)
    return m / (m.max() + 1e-9), -1, n


def d_pitting(rng, roll):
    S, m = RENDER, np.zeros((RENDER, RENDER))
    cx, cy = rng.uniform(30, S - 30, 2)
    spread = rng.uniform(12, 45)
    n = int(rng.integers(15, 70))
    for _ in range(n):
        x, y = np.clip(rng.normal([cx, cy], spread), 2, S - 3)
        r = rng.uniform(1.1, 2.8)
        m = np.maximum(m, ellipse(x, y, r, r * rng.uniform(0.7, 1.0), rng.uniform(0, np.pi), soft=0.8))
    return m, -1, n


def d_patches(rng, roll):
    S = RENDER
    n = int(rng.integers(1, 4))
    m = np.zeros((S, S))
    for _ in range(n):
        f = ndi.gaussian_filter(rng.normal(size=(S, S)), rng.uniform(6, 12))
        f = (f - f.mean()) / (f.std() + 1e-9)
        cx, cy = rng.uniform(25, S - 25, 2)
        env = ellipse(cx, cy, rng.uniform(18, 45), rng.uniform(14, 40), rng.uniform(0, np.pi), soft=12)
        m = np.maximum(m, np.clip((f + 0.6) * env, 0, 1))
    m = ndi.gaussian_filter(m, 2.0)
    return m / (m.max() + 1e-9), rng.choice([1, -1]), n


DEFECTS = {"scratch": d_scratch, "crack": d_crack, "inclusion": d_inclusion,
           "pitting": d_pitting, "patches": d_patches}

# базовий контраст дефекту (в одиницях яскравості) при severity = 1
BASE_CONTRAST = {"scratch": 62, "crack": 75, "inclusion": 55, "pitting": 72, "patches": 42}


# один семпл
def make_sample(label, rng):
    cls = CLASSES[label]
    img, roll = background(rng)
    severity = float(rng.uniform(0.3, 1.0))
    n_obj, area = 0, 0.0

    if cls != "normal":
        mask, sign, n_obj = DEFECTS[cls](rng, roll)
        img += sign * severity * BASE_CONTRAST[cls] * mask
        area = float((mask > 0.25).mean())
    else:
        severity = 0.0

    # «пил» - дрібні хибні цятки на будь-якому класі (складні негативи)
    n_dust = int(rng.poisson(1.2))
    for _ in range(n_dust):
        x, y = rng.uniform(3, RENDER - 3, 2)
        r = rng.uniform(0.7, 1.6)
        img += rng.choice([1, -1]) * rng.uniform(10, 30) * ellipse(x, y, r, r, 0, soft=0.8)

    # оптика та сенсор
    blur = float(rng.uniform(0.0, 1.2))
    if blur > 0.05:
        img = ndi.gaussian_filter(img, blur)
    img = img.reshape(OUT, 2, OUT, 2).mean(axis=(1, 3))      # 128 -> 64, усереднення
    contrast = float(rng.uniform(0.8, 1.2))
    brightness = float(rng.uniform(-15, 15))
    img = (img - img.mean()) * contrast + img.mean() + brightness
    noise = float(rng.uniform(1.5, 9.0))
    img += rng.normal(0, noise, img.shape)
    img = np.clip(np.round(img), 0, 255).astype(np.uint8)

    meta = dict(severity=round(severity, 4), n_objects=int(n_obj), defect_area_frac=round(area, 5),
                n_dust=n_dust, rolling_angle=round(float(roll), 2), blur_sigma=round(blur, 3),
                contrast=round(contrast, 3), brightness=round(brightness, 2),
                noise_sigma=round(noise, 3))
    return img, meta

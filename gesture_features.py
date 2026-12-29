import numpy as np

FINGER_CHAINS = [
    [0, 1, 2, 3, 4],
    [0, 5, 6, 7, 8],
    [0, 9, 10, 11, 12],
    [0, 13, 14, 15, 16],
    [0, 17, 18, 19, 20]
]


def angle(a, b, c):

    ba = a - b
    bc = c - b

    norm = np.linalg.norm(ba) * np.linalg.norm(bc)

    if norm < 1e-8:
        return 0.0

    cosine = np.clip(
        np.dot(ba, bc) / norm,
        -1.0, 1.0
    )

    return np.arccos(cosine) / np.pi


def build_features(raw_features):

    points = np.asarray(
        raw_features,
        dtype=np.float32
    ).reshape(21, 3)

    features = list(points.flatten())

    # 15 angles articulaires
    for chain in FINGER_CHAINS:

        for i in range(1, 4):

            features.append(angle(
                points[chain[i - 1]],
                points[chain[i]],
                points[chain[i + 1]]
            ))

    # 5 ratios de flexion
    for chain in FINGER_CHAINS:

        length = sum(
            np.linalg.norm(
                points[chain[i + 1]] - points[chain[i]]
            )
            for i in range(1, 4)
        )

        direct = np.linalg.norm(
            points[chain[-1]] - points[chain[1]]
        )

        features.append(
            direct / max(length, 1e-8)
        )

    tips = [4, 8, 12, 16, 20]

    # 10 distances entre les doigts
    for i in range(len(tips)):

        for j in range(i + 1, len(tips)):

            features.append(np.linalg.norm(
                points[tips[i]] - points[tips[j]]
            ))

    # 5 distances entre les doigts et le poignet
    for tip in tips:

        features.append(np.linalg.norm(
            points[tip] - points[0]
        ))

    return np.array(features, dtype=np.float32)
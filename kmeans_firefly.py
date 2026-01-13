import numpy as np

# =========================
# DATASET (12 data, 4 atribut)
# =========================
X = np.array([
    [1,2,1,2],
    [1,1,2,2],
    [2,2,1,1],
    [2,1,2,1],
    [8,8,9,8],
    [9,8,8,9],
    [8,9,8,8],
    [9,9,9,8],
    [4,5,4,5],
    [5,4,5,4],
    [4,4,5,5],
    [5,5,4,4]
], dtype=float)

K = 3  # jumlah cluster

# =========================
# Fungsi hitung SSE + label cluster
# =========================
def compute_sse(X, centroids):
    sse = 0.0
    labels = []
    for xi in X:
        dists = np.linalg.norm(xi - centroids, axis=1)  # jarak ke C1,C2,C3
        k = np.argmin(dists)  # ambil centroid terdekat
        labels.append(k)
        sse += dists[k]**2    # SSE = jumlah kuadrat jarak minimum
    return sse, np.array(labels)

# =========================
# Update centroid (aturan K-Means)
# =========================
def update_centroids(X, labels, K):
    new_c = np.zeros((K, X.shape[1]))
    for k in range(K):
        members = X[labels == k]
        if len(members) > 0:
            new_c[k] = members.mean(axis=0)  # centroid = rata-rata anggota cluster
        else:
            new_c[k] = X[np.random.randint(0, len(X))]  # jika cluster kosong
    return new_c

# =========================
# Parameter Firefly Algorithm
# =========================
beta = 0.5
alpha = 0.2
max_iter = 10

# Inisialisasi Firefly sesuai soal
fireflies = [
    np.array([[1,2,1,2],
              [8,8,8,8],
              [4,5,4,5]], dtype=float),   # Firefly 1

    np.array([[2,1,2,1],
              [9,9,9,8],
              [5,4,5,4]], dtype=float)    # Firefly 2
]

# Fungsi jarak antar firefly
def firefly_distance(c1, c2):
    return np.linalg.norm(c1.flatten() - c2.flatten())

best_sse = float("inf")
best_centroids = None
best_labels = None

# =========================
# Proses Iterasi Firefly + K-Means
# =========================
for it in range(max_iter):
    fitness = []
    labels_list = []

    # Hitung SSE tiap firefly
    for f in fireflies:
        sse, labels = compute_sse(X, f)
        fitness.append(sse)
        labels_list.append(labels)

    fitness = np.array(fitness)

    # Simpan solusi terbaik
    idx_best = np.argmin(fitness)
    if fitness[idx_best] < best_sse:
        best_sse = fitness[idx_best]
        best_centroids = fireflies[idx_best].copy()
        best_labels = labels_list[idx_best].copy()

    # Gerakkan firefly yang buruk menuju yang lebih baik
    new_fireflies = []
    for i in range(len(fireflies)):
        ci = fireflies[i].copy()

        for j in range(len(fireflies)):
            if fitness[j] < fitness[i]:
                cj = fireflies[j]
                r = firefly_distance(ci, cj)
                ci = ci + beta * np.exp(-r**2) * (cj - ci) + alpha * np.random.uniform(-1, 1, ci.shape)

        # Setelah bergerak, lakukan update centroid ala K-Means
        _, lbl_temp = compute_sse(X, ci)
        ci = update_centroids(X, lbl_temp, K)

        new_fireflies.append(ci)

    fireflies = new_fireflies

    print(f"Iterasi {it+1}: SSE Firefly = {fitness}, Best SSE = {best_sse:.4f}")

# =========================
# Hasil akhir
# =========================
print("\n=== HASIL TERBAIK ===")
print("Best SSE:", best_sse)
print("Best Centroids:\n", best_centroids)

print("\nHasil cluster tiap data:")
for idx, lbl in enumerate(best_labels):
    print(f"D{idx+1} -> Cluster {lbl+1}")

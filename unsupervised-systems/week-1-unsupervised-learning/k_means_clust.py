import numpy as np
import matplotlib.pyplot as plt


def kmeans_init_centroids(X: np.ndarray, K:int) -> np.ndarray:
    """
    Randomly initializes K centroids from the dataset X.
    """
    rand_idx = np.random.permutation(X.shape[0])
    centroids = X[rand_idx[:K]]
    return centroids


def find_closest_centroids(X:np.ndarray, centroids: np.ndarray) -> np.ndarray:
    """
    Computes the centroid memberships for every example
    
    Args:
        X (ndarray): (m, n) Input values      
        centroids (ndarray): (K, n) centroids
    
    Returns:
        idx (array_like): (m,) closest centroids
    """

    K = centroids.shape[0]
    distances = np.zeros((X.shape[0], K))

    for j in range(K):
        distances[:,j] = np.linalg.norm(X - centroids[j], axis=1)

    return np.argmin(distances, axis=1)

def compute_centroids(X: np.ndarray, idx: np.ndarray, K:int) -> np.ndarray:
    """
    Returns the new centroids by computing the means of the 
    data points assigned to each centroid.
    
    Args:
        X (ndarray):   (m, n) Data points
        idx (ndarray): (m,) Array containing index of closest centroid for each 
                       example in X. Concretely, idx[i] contains the index of 
                       the centroid closest to example i
        K (int):       number of centroids
    
    Returns:
        centroids (ndarray): (K, n) New centroids computed
    """

    m, n = X.shape

    centroids = np.zeros((K, n))

    for j in range(K):
        # points assigned to j
        pts_in_j = X[idx==j]
        
        if len(pts_in_j):
            centroids[j] = np.mean(pts_in_j, axis=0)

    return centroids 

def compute_distortion(X, centroids, idx):
    """
    Computes the K-Means distortion cost J = (1/m) * sum(||x^(i) - mu_{c^(i)}||^2).
    """
    sq_errors = np.sum((X - centroids[idx])**2, axis=1)
    return np.mean(sq_errors)

def run_kMeans(X, initial_centroids, max_iter=100, tol=1e-4):
    
    m, n = X.shape
    K = initial_centroids.shape[0]
    centroids = initial_centroids.copy()
    J_history = []

    idx = np.zeros((m, ),dtype=int)

    for i in range(max_iter):
        # 1. Assign each example to closest centroid
        idx = find_closest_centroids(X, centroids)


        # 2. Save current centroids and update to new group means
        prev_centroids = centroids.copy()
        centroids = compute_centroids(X, idx, K)

        # 3. Compute and log distortion cost J after centroid update
        J = compute_distortion(X, centroids, idx)
        J_history.append(J)

        print(f"Iteration {i:2d}/{max_iter - 1} | Distortion J: {J:.6f}")

        # 4. Stop early if centroids barely moved
        centroid_shift = np.sum((centroids - prev_centroids) ** 2)
        if centroid_shift <= tol:
            print(f"Converged at iteration {i} (centroid shift: {centroid_shift:.6f})")
            break

    return centroids, idx, J_history


if __name__ == "__main__":
    from pathlib import Path

    np.random.seed(42)

    data_dir = Path(__file__).resolve().parent.parent / "data"
    image_path = data_dir / "bird_small.png"

    image = plt.imread(image_path)

    if image.ndim != 3:
        raise ValueError(f"Expected an RGB image, got shape {image.shape}")

    if image.shape[-1] == 4:
        image = image[..., :3]

    height, width, channels = image.shape
    pixels = image.reshape(-1, channels)

    # Normalize to 8-bit values so centroids and the reconstructed image are consistent.
    if pixels.max() <= 1.0:
        pixels = pixels * 255.0

    K = 16
    initial_centroids = kmeans_init_centroids(pixels, K)
    centroids, idx, J_history = run_kMeans(
        pixels,
        initial_centroids,
        max_iter=20,
        tol=1e-4,
    )

    compressed_pixels = centroids[idx].reshape(height, width, channels)
    if compressed_pixels.max() > 1.0:
        compressed_pixels = np.clip(compressed_pixels / 255.0, 0.0, 1.0)

    output_path = Path("/tmp/bird_small_compressed.png")
    plt.imsave(output_path, compressed_pixels)

    print(f"Loaded image: {image_path} ({height} x {width}, {channels} channels)")
    print(f"Preprocessed pixels: {pixels.shape}")
    print(f"Final distortion: {J_history[-1]:.6f}")
    print(f"Saved compressed image: {output_path}")
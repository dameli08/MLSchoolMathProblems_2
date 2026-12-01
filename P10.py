import matplotlib.pyplot as plt
import numpy as np


def load_image(path=None):
    if path is not None:
        image = plt.imread(path)
        if image.ndim == 3:
            image = image.mean(axis=2)
        return np.asarray(image, dtype=float)

    x = np.linspace(-3, 3, 300)
    y = np.linspace(-3, 3, 200)
    x_grid, y_grid = np.meshgrid(x, y)
    image = np.sin(x_grid) * np.cos(y_grid) + x_grid / 10
    rng = np.random.default_rng(42)
    return image + rng.normal(scale=0.05, size=image.shape)


def singular_value_analysis(image):
    u, singular_values, vt = np.linalg.svd(image, full_matrices=False)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.semilogy(singular_values, "o-", markersize=3)
    ax.set_title("Singular values")
    ax.set_xlabel("Index")
    ax.set_ylabel("Singular value")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()

    for k in (1, 5, 20, 50):
        approximation = (
            u[:, :k] @ np.diag(singular_values[:k]) @ vt[:k, :]
        )
        residual = np.linalg.norm(image - approximation)
        tail = np.sqrt(
            np.sum(singular_values[k:] ** 2)
        )
        storage_ratio = k * (image.shape[0] + image.shape[1] + 1) / (
            image.shape[0] * image.shape[1]
        )

        fig, ax = plt.subplots(figsize=(9, 6))
        ax.imshow(approximation, cmap="gray")
        ax.set_title(
            f"Rank-{k} approximation  "
            f"(residual={residual:.4f}, storage={storage_ratio:.3f})"
        )
        ax.axis("off")
        plt.tight_layout()
        plt.show()

        print(f"k={k}: residual={residual:.6f}, tail={tail:.6f}")

    spectral_norm = np.linalg.norm(image, 2)
    frobenius_norm = np.linalg.norm(image)
    frobenius_from_singular = np.sqrt(
        np.sum(singular_values ** 2)
    )

    print(f"Largest singular value: {singular_values[0]:.6f}")
    print(f"Spectral norm: {spectral_norm:.6f}")
    print(f"Frobenius norm: {frobenius_norm:.6f}")
    print(f"Frobenius norm from singular values: {frobenius_from_singular:.6f}")


if __name__ == "__main__":
    source_image = load_image()
    singular_value_analysis(source_image)

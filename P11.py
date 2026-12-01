import matplotlib.pyplot as plt
import numpy as np


def principal_component_analysis():
    rng = np.random.default_rng(42)
    covariance = np.array([[3.0, 1.5], [1.5, 1.0]])
    data = rng.multivariate_normal([0, 0], covariance, size=500)

    centered = data - data.mean(axis=0)
    scatter = centered.T @ centered / centered.shape[0]

    eigenvalues_cov, eigenvectors_cov = np.linalg.eigh(scatter)
    order = np.argsort(eigenvalues_cov)[::-1]
    eigenvalues_cov = eigenvalues_cov[order]
    eigenvectors_cov = eigenvectors_cov[:, order]

    u, singular_values, vt = np.linalg.svd(centered, full_matrices=False)
    directions_svd = vt.T
    eigenvalues_svd = singular_values ** 2 / centered.shape[0]

    for column in range(2):
        if np.dot(eigenvectors_cov[:, column], directions_svd[:, column]) < 0:
            directions_svd[:, column] *= -1

    print("Eigenvalue comparison:")
    for covariance_eigenvalue, svd_eigenvalue in zip(
        eigenvalues_cov, eigenvalues_svd
    ):
        print(
            f"covariance={covariance_eigenvalue:.6f}, "
            f"SVD={svd_eigenvalue:.6f}"
        )

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(data[:, 0], data[:, 1], alpha=0.55, s=18)
    origin = centered.mean(axis=0) + data.mean(axis=0)

    for index, (direction, eigenvalue) in enumerate(
        zip(directions_svd, eigenvalues_svd)
    ):
        length = np.sqrt(eigenvalue) * 2
        endpoint = data.mean(axis=0) + length * direction
        ax.arrow(
            data.mean(axis=0)[0],
            data.mean(axis=0)[1],
            endpoint[0] - data.mean(axis=0)[0],
            endpoint[1] - data.mean(axis=0)[1],
            head_width=0.12,
            length_includes_head=True,
            color=f"C{index + 1}",
            linewidth=2,
        )

    ax.set_title("Data and principal directions")
    ax.set_xlabel("Feature 1")
    ax.set_ylabel("Feature 2")
    ax.axis("equal")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()

    first_component = centered @ directions_svd[:, 0]
    reconstruction = (
        first_component[:, np.newaxis] @ directions_svd[:, :1].T
    )
    reconstruction += data.mean(axis=0)
    reconstruction_error = np.mean(
        np.sum((data - reconstruction) ** 2, axis=1)
    )
    variance_first = eigenvalues_svd[0] / np.sum(eigenvalues_svd)

    print(f"Variance explained by first component: {variance_first:.4f}")
    print(f"Mean squared reconstruction error: {reconstruction_error:.6f}")

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(data[:, 0], data[:, 1], alpha=0.35, s=18)
    ax.scatter(
        reconstruction[:, 0],
        reconstruction[:, 1],
        alpha=0.75,
        s=18,
        color="C3",
    )
    ax.set_title("Data and rank-one reconstruction")
    ax.set_xlabel("Feature 1")
    ax.set_ylabel("Feature 2")
    ax.axis("equal")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()


def low_dimensional_subspace():
    rng = np.random.default_rng(42)
    coordinates = rng.normal(size=(500, 2))
    basis = rng.normal(size=(2, 10))
    data = coordinates @ basis
    data = data + 0.05 * rng.normal(size=(500, 10))

    centered = data - data.mean(axis=0)
    scatter = centered.T @ centered
    eigenvalues = np.linalg.eigvalsh(scatter)[::-1]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(np.arange(1, 11), eigenvalues, "o-")
    ax.set_title("Eigenvalues of the covariance matrix")
    ax.set_xlabel("Component")
    ax.set_ylabel("Eigenvalue")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()

    print("Eigenvalues:")
    print(np.array2string(eigenvalues, precision=4))


if __name__ == "__main__":
    principal_component_analysis()
    low_dimensional_subspace()

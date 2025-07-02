# this code has functions you can call when debugging with the evaluate function in python


def plot_2d(X, y=None):
    import matplotlib.pyplot as plt
    plt.figure(figsize=(6, 6))
    if y is not None:
        plt.scatter(X[:, 0], X[:, 1], c=y, cmap="coolwarm", alpha=0.7)
    else:
        plt.scatter(X[:, 0], X[:, 1], alpha=0.7)
    plt.xlabel("Feature 1")
    plt.ylabel("Feature 2")
    plt.title("Scatterplot of X (2D)")
    plt.grid(True)
    plt.tight_layout()
    plt.show()
import warnings

import matplotlib.pyplot as plt

warnings.filterwarnings("ignore", category=UserWarning, module="matplotlib")


def show(
    images,
    texts,
    labels_map=None,
    is_show=False,
    save_path="./output/output.png"
):
    # Create a 4x1 subgraph layout
    _, axes = plt.subplots(1, len(images))

    for i, image in enumerate(images):
        # Show the images
        axes[i].imshow(image.detach().cpu()[0].permute(1, 2, 0).numpy())
        
        axes[i].set_title(texts[i])

    # Adjust the layout to avoid overlapping
    plt.tight_layout()
    if save_path is not None:
        plt.savefig(str(save_path), dpi=300)
    # Show the images
    if is_show:
        plt.show()
    plt.close()

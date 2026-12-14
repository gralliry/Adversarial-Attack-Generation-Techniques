"""Load torchvision datasets for image classification."""

from torchvision import datasets, transforms


def load_dataset(name, root, download=False):
    transform = transforms.ToTensor()
    name = name.lower()

    if name == "cifar10":
        return (datasets.CIFAR10(root, train=True, download=download, transform=transform),
                datasets.CIFAR10(root, train=False, download=download, transform=transform))
    if name == "cifar100":
        return (datasets.CIFAR100(root, train=True, download=download, transform=transform),
                datasets.CIFAR100(root, train=False, download=download, transform=transform))
    if name == "mnist":
        return (datasets.MNIST(root, train=True, download=download, transform=transform),
                datasets.MNIST(root, train=False, download=download, transform=transform))
    if name == "imagenet":
        return (datasets.ImageNet(root, split="train", transform=transform),
                datasets.ImageNet(root, split="val", transform=transform))
    raise ValueError(f"Unknown dataset: {name}")

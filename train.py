# @Description:
import argparse
import os

import torch.optim
from torch.utils.data.dataloader import DataLoader
from torch.utils.tensorboard.writer import SummaryWriter
from torchvision import transforms
from tqdm import tqdm

from classifier import create_classifier
from dataset import load_dataset

parser = argparse.ArgumentParser()

parser.add_argument("-e", "--epoch", default=200, type=int, help="Training times")
parser.add_argument("-b", "--batch_size", default=1024, type=int, help="Batch size")
parser.add_argument("-n", "--name", default="model", type=str, help="Name of model")
weights = parser.add_mutually_exclusive_group()
weights.add_argument("-p", "--path", default="", type=str, help="Path to a timm model state_dict")
weights.add_argument("--pretrained", action="store_true", help="Initialize with timm pretrained weights")
parser.add_argument("--model", default="resnet18", help="timm model name")
parser.add_argument("--dataset", default="cifar10", help="torchvision classification dataset name")
parser.add_argument("--data-root", default="./datasets")
parser.add_argument("--download", action="store_true", help="Download the dataset if supported")
parser.add_argument("-lr", "--learning_rate", default=0.10, type=float, help="Learning rate")

args = parser.parse_args()



def main():
    train_datasets, test_datasets = load_dataset(args.dataset, args.data_root, download=args.download)
    num_classes = len(train_datasets.classes)

    assert train_datasets.transform is not None
    train_datasets.transform = transforms.Compose([
        train_datasets.transform,
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
    ])

    # DataLoader
    train_dataloader = DataLoader(train_datasets, batch_size=args.batch_size, shuffle=True, num_workers=0)
    test_dataloader = DataLoader(test_datasets, batch_size=args.batch_size, shuffle=False, num_workers=0)

    # Device
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Using device:", device)

    # Loss function
    criterion = torch.nn.CrossEntropyLoss().to(device)

    # Recognition model (original model)
    model = create_classifier(args.model, num_classes=num_classes, pretrained=args.pretrained,
                              weights_path=args.path).to(device)

    name = args.name

    # Optimizer
    """
    Two optimizers were chosen in terms of the loss function，Adam and SGD。
    In practice, it was found that SGD stochastic gradient descent was more suitable.
    """
    # Optimizer Scheduler
    optimizer = torch.optim.SGD(model.parameters(), lr=args.learning_rate, momentum=0.9, weight_decay=5e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epoch)

    os.makedirs(f"./tensorboard/{name}", exist_ok=True)
    os.makedirs(f"./parameter/{name}", exist_ok=True)
    # Recorder
    writer = SummaryWriter(f"./tensorboard/{name}")
    # Number of training rounds
    for epoch in range(1, args.epoch + 1):
        model.train()
        train_num = 0
        train_loss = 0
        train_accuracy = 0
        for imgs, targets in tqdm(train_dataloader, desc=f"Train:{epoch}/{args.epoch}"):
            # print(torch.min(imgs), torch.max(imgs))
            imgs, targets = imgs.to(device), targets.to(device)
            optimizer.zero_grad()

            output = model(imgs)
            loss = criterion(output, targets)

            loss.backward()
            optimizer.step()

            train_num += imgs.size(0)
            train_loss += loss.item() * imgs.size(0)
            train_accuracy += targets.eq(output.argmax(dim=1)).sum().item()

        # test
        model.eval()
        test_num = 0
        test_loss = 0
        test_accuracy = 0
        for imgs, targets in tqdm(test_dataloader, desc=f"Eval :{epoch}/{args.epoch}"):
            imgs, targets = imgs.to(device), targets.to(device)

            output = model(imgs)

            loss = criterion(output, targets)

            test_num += imgs.size(0)
            test_loss += loss.item() * imgs.size(0)
            test_accuracy += targets.eq(output.argmax(dim=1)).sum().item()

        # Record the accuracy and loss of the total training step
        print(f"Train Loss    : {train_loss / train_num}")
        writer.add_scalar("train_loss", train_loss / train_num, epoch)
        print(f"Train Accuracy: {train_accuracy / train_num}")
        writer.add_scalar("train_accuracy", train_accuracy / train_num, epoch)
        print(f"Test  Loss    : {test_loss / test_num}")
        writer.add_scalar("test_loss", test_loss / test_num, epoch)
        print(f"Test  Accuracy: {test_accuracy / test_num}")
        writer.add_scalar("test_accuracy", test_accuracy / test_num, epoch)

        # Save the training parameter file
        checkpoint = f"./parameter/{name}/{test_accuracy / test_num:.7f}-{epoch}.pth"
        torch.save(model.backbone.state_dict(), checkpoint)
        print(f"Saved checkpoint: {checkpoint}")

        # Adjust the learning rate
        scheduler.step()
    # tensorboard --logdir=tensorboard/{model_name} --port=6008
    writer.close()


if __name__ == "__main__":
    main()

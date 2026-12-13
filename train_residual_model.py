# @Description: This is used to train the disturbance generation model required by the UPSET method
import argparse
import os.path

import torch
from torch.utils.data.dataloader import DataLoader
from torchvision import transforms
from torchvision.datasets import CIFAR10
from tqdm import tqdm

from attack.upset import ResidualModel
from models import DefaultModel

parser = argparse.ArgumentParser()

parser.add_argument("-t", "--target", default=-1, type=int, choices=range(-1, 10),
                    help="针对的target(-1,0~9)")
parser.add_argument("-e", "--epoch", default=200, type=int, help="epoch")
parser.add_argument("-b", "--batch_size", default=512, type=int, help="Batch Size")
parser.add_argument("-lr", "--learning_rate", default=0.1, type=float, help="learning rate")
parser.add_argument("-pim", "--path_indentify_model", required=True, type=str, help="path of indentify model")
parser.add_argument("-prm", "--path_residual_model", default="", type=str, help="path of residual model")

args = parser.parse_args()


# CUDA_LAUNCH_BLOCKING=1 TORCH_USE_CUDA_DSA=1 python train_residual_model.py -pim parameter/ResNet18/0.pth -t -1
def criterion(epsilon, output, target, is_targeted):
    classification_loss = torch.nn.functional.cross_entropy(output, target)
    return 50 + (10 if is_targeted else -10) * classification_loss + 0.001 * epsilon.abs().mean()


def main():
    is_targeted = args.target != -1

    transform_train = transforms.Compose([
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
    ])

    transform_test = transforms.Compose([
        transforms.ToTensor(),
    ])
    # DataSet
    train_datasets = CIFAR10("./datasets", train=True, transform=transform_train)

    test_datasets = CIFAR10("./datasets", train=False, transform=transform_test)

    # DataLoader
    train_dataloader = DataLoader(train_datasets, batch_size=args.batch_size, shuffle=True, num_workers=14,
                                  drop_last=True)
    test_dataloader = DataLoader(test_datasets, batch_size=args.batch_size, shuffle=False, num_workers=14,
                                 drop_last=True)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # -------------------Load the recognition model here-------------------
    right_model = DefaultModel().to(device)
    right_model.load_state_dict(torch.load(args.path_indentify_model, weights_only=True, map_location=device))
    right_model.eval()
    right_model.requires_grad_(False)

    # -------------------Load the UPSET interference model here-------------------
    residual_model = ResidualModel().to(device)
    if args.path_residual_model:
        residual_model.load_state_dict(torch.load(args.path_residual_model, weights_only=True, map_location=device))

    optimizer = torch.optim.SGD(residual_model.parameters(), lr=args.learning_rate, momentum=0.9, weight_decay=5e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epoch)

    pardir = f"./parameter/UPSET/{args.target}"
    os.makedirs(pardir, exist_ok=True)
    for epoch in range(1, args.epoch + 1):
        residual_model.train()
        for images, target in tqdm(train_dataloader, desc=f"Train:{epoch}/{args.epoch}"):
            images = images.to(device)
            if is_targeted:
                attack_target = torch.full_like(target, args.target, device=device)
            else:
                attack_target = target.to(device)

            optimizer.zero_grad()

            epsilon = residual_model(images)
            attack_images = torch.clamp(epsilon + images, 0, 1)
            attack_output = right_model(attack_images)

            loss = criterion(epsilon, attack_output, attack_target, is_targeted)

            loss.backward()
            optimizer.step()

        # Keep the all-sample count used in checkpoint filenames.
        accuracy = 0
        eligible_successes = 0
        eligible_num = 0
        total_loss = 0
        total_num = 0
        residual_model.eval()
        with torch.no_grad():
            for images, target in tqdm(test_dataloader, desc=f"Eval :{epoch}/{args.epoch}"):
                images = images.to(device)
                target = target.to(device)
                clean_prediction = right_model(images).argmax(1)
                epsilon = residual_model(images)

                attack_images = torch.clamp(epsilon + images, 0, 1)
                attack_output = right_model(attack_images)

                attack_prediction = attack_output.argmax(1)
                eligible = clean_prediction.eq(target)
                if is_targeted:
                    attack_target = torch.full_like(target, args.target)
                    success = attack_prediction.eq(attack_target)
                    eligible &= target.ne(attack_target)
                else:
                    attack_target = target
                    success = attack_prediction.ne(target)

                accuracy += success.sum().item()
                eligible_successes += (success & eligible).sum().item()
                eligible_num += eligible.sum().item()
                loss = criterion(epsilon, attack_output, attack_target, is_targeted)
                total_loss += loss.item() * images.size(0)
                total_num += images.size(0)

        scheduler.step()

        if total_num:
            torch.save(residual_model.state_dict(), f"{pardir}/{accuracy / total_num:.7f}-{epoch}.pth")
            all_sample_rate = str(accuracy / total_num)
            average_loss = str(total_loss / total_num)
        else:
            all_sample_rate = average_loss = "N/A"
            print("No evaluation samples; checkpoint not saved.")

        rate_name = "Targeted target hit rate" if is_targeted else "Untargeted error rate"
        print(f"{rate_name} (all evaluated samples): {all_sample_rate} ({accuracy}/{total_num})")
        success_rate = str(eligible_successes / eligible_num) if eligible_num else "N/A"
        eligible_description = "clean correct, true label != target" if is_targeted else "clean correct"
        print(f"Attack success rate ({eligible_description}): {success_rate} ({eligible_successes}/{eligible_num})")
        print(f"Test loss: {average_loss}")


if __name__ == "__main__":
    main()

# @Description:
import argparse

import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from tqdm import tqdm

from attack import (
    CW,
    FGSM,
    I_FGSM,
    JSMA,
    L_BFGS,
    MI_FGSM,
    ONE_PIXEL,
    UPSET,
    DeepFool,
    ResidualModel,
)
from models import DefaultModel


def format_rate(numerator, denominator):
    if denominator == 0:
        return f"{numerator}/{denominator} (N/A: denominator is zero)"
    return f"{numerator}/{denominator} ({numerator / denominator:.2%})"


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "-m", "--method", required=True, type=str.upper,
        choices=["L-BFGS", "FGSM", "I-FGSM", "JSMA", "ONE-PIXEL", "CW", "DEEPFOOL", "MI-FGSM", "UPSET"],
        help="Attack method",
    )
    parser.add_argument(
        "-c", "--count", default=1000, type=int,
        help="Number of samples to test (default: 1000; limited to dataset size)",
    )
    parser.add_argument("-p", "--path", required=True, help="Path to the classifier weights")
    parser.add_argument(
        "-t", "--target", type=int, choices=range(10),
        help="Fixed target class (0-9). JSMA defaults to the next class. For UPSET, "
             "the target must match the generator's training target; omit it for an untargeted generator.",
    )
    parser.add_argument(
        "--upset-path", help="Path to trained UPSET generator weights (required for UPSET)",
    )
    args = parser.parse_args(argv)
    if args.count <= 0:
        parser.error("--count must be a positive integer")
    if args.method == "DEEPFOOL" and args.target is not None:
        parser.error("DeepFool is untargeted and does not accept --target")
    if args.method == "UPSET" and not args.upset_path:
        parser.error("--upset-path is required for UPSET")

    transform = transforms.Compose([transforms.ToTensor()])
    dataset = datasets.CIFAR10("./datasets", train=False, transform=transform)
    max_counter = min(args.count, len(dataset))
    dataloader = DataLoader(
        Subset(dataset, range(max_counter)), batch_size=1, shuffle=False, num_workers=4,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = DefaultModel().to(device)
    model.load_state_dict(torch.load(args.path, map_location=device, weights_only=True))
    model.eval()
    print("The Pre-Trained Model is Loaded")

    is_targeted = args.method == "JSMA" or args.target is not None
    selectable_attacks = {
        "L-BFGS": L_BFGS,
        "FGSM": FGSM,
        "I-FGSM": I_FGSM,
        "ONE-PIXEL": ONE_PIXEL,
        "CW": CW,
        "MI-FGSM": MI_FGSM,
    }
    if args.method in selectable_attacks:
        attacker = selectable_attacks[args.method](model=model, device=device, is_targeted=is_targeted)
    elif args.method == "JSMA":
        attacker = JSMA(model=model, device=device)
    elif args.method == "DEEPFOOL":
        attacker = DeepFool(model=model, device=device)
    else:
        residual_model = ResidualModel().to(device)
        residual_model.load_state_dict(torch.load(args.upset_path, map_location=device, weights_only=True))
        residual_model.eval()
        attacker = UPSET(model=model, residual_model=residual_model, device=device)

    print(f"Total Test Num: {max_counter}")
    total_num = 0
    clean_correct = 0
    attack_correct = 0
    eligible_num = 0
    successful_num = 0

    for image, true_label in tqdm(dataloader, desc="Test", total=max_counter):
        image, true_label = image.to(device), true_label.to(device)
        if args.target is not None:
            attack_target = torch.full_like(true_label, args.target)
        elif args.method == "JSMA":
            attack_target = (true_label + 1) % 10
        else:
            attack_target = true_label

        with torch.no_grad():
            clean_prediction = model(image).argmax(dim=1)
        pert_image = attacker.attack(image, torch.nn.functional.one_hot(attack_target, num_classes=10))
        with torch.no_grad():
            attack_prediction = model(pert_image).argmax(dim=1)

        clean_matches = clean_prediction.eq(true_label)
        attack_matches = attack_prediction.eq(true_label)
        eligible = clean_matches
        if is_targeted:
            eligible = eligible & attack_target.ne(true_label)
            success = attack_prediction.eq(attack_target)
        else:
            success = ~attack_matches

        total_num += image.size(0)
        clean_correct += clean_matches.sum().item()
        attack_correct += attack_matches.sum().item()
        eligible_num += eligible.sum().item()
        successful_num += (eligible & success).sum().item()

    print(f"Clean accuracy: {format_rate(clean_correct, total_num)}")
    print(f"After-attack accuracy: {format_rate(attack_correct, total_num)}")
    print(f"Attack success rate: {format_rate(successful_num, eligible_num)}")


if __name__ == "__main__":
    main()

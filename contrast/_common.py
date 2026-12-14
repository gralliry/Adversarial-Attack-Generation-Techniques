"""Shared command-line and evaluation flow for individual attack scripts."""

import argparse
import os
import sys
from pathlib import Path

# Directly executed scripts have contrast/, rather than the project root, on sys.path.
_project_root = str(Path(__file__).resolve().parent.parent)
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

import torch

from classifier import create_classifier
from dataset import load_dataset

if __package__:
    from ._plot import show
else:
    from _plot import show


def run(name, add_arguments, create_attacker, create_policy):
    """Parse method-specific options and run its attacker over the test data.

    add_arguments(parser) adds method options; create_attacker(model, device,
    args) returns an object with an attack(image, label) method.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument('-p', '--path', required=True,
                        help="The path of the model parameter file")
    parser.add_argument('--model', default='resnet18', help="timm model name")
    parser.add_argument('--dataset', default='cifar10', help='torchvision classification dataset name')
    parser.add_argument('--data-root', default='./datasets')
    parser.add_argument('--download', action='store_true', help="Download the dataset if supported")
    parser.add_argument('-os', '--only_success', action='store_true',
                        help="Only save successful attacks on initially correct samples")
    parser.add_argument('-or', '--only_right', action='store_true',
                        help="Only generate attacks on initially correct samples")
    add_arguments(parser)
    args = parser.parse_args()
    _, dataset = load_dataset(args.dataset, args.data_root, download=args.download)
    classes = dataset.classes
    num_classes = len(classes)
    policy = create_policy(args, parser, num_classes)

    dataloader = torch.utils.data.dataloader.DataLoader(dataset, batch_size=1, shuffle=True, num_workers=0)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = create_classifier(args.model, num_classes=num_classes, weights_path=args.path).to(device)
    model.eval()
    print('The Pre-Training Model is Loaded')
    attacker = create_attacker(model, device, args)
    method = name.upper()
    os.makedirs(f'./output/{method}', exist_ok=True)
    print('The Attack Model has been Created')

    num = 0
    num_try = 0
    for image, label in dataloader:
        num_try += 1
        image, label = image.to(device), label.to(device)
        if policy.skip(label, args):
            continue
        with torch.no_grad():
            origin_output = model(image)
        if (args.only_right or args.only_success) and origin_output.argmax(1).item() != label.item():
            continue

        print(f'Generating Attack Samples...Try: {num_try}', end='\r')
        attack_image = attacker.attack(image, policy.label(label))
        with torch.no_grad():
            attack_output = model(attack_image)
        if args.only_success and not policy.successful(attack_output.argmax(1).item(), label):
            continue

        show(
            [image, attack_image],
            [
                f'True: {classes[label.item()]}\nPredict: {classes[origin_output.argmax(1).item()]}',
                (f'Expect: {policy.expectation(classes, label)}\n'
                 f'Attacked: {classes[attack_output.argmax(1).item()]}'),
            ],
            is_show=False, save_path=f'./output/{method}/{num}.png',
        )
        num += 1
        num_try = 0
        input('\nCompleted! Enter Any to Continue Generating...')

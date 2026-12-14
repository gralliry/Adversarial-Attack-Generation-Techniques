"""Attack-specific label selection and success criteria."""

import torch


class Untargeted:
    def __init__(self, args, parser, num_classes):
        pass

    def label(self, label):
        return label

    def skip(self, label, args):
        return False

    def successful(self, prediction, label):
        return prediction != label.item()

    def expectation(self, classes, label):
        return f'not {classes[label.item()]}'


class Targeted:
    def __init__(self, args, parser, num_classes):
        self.target = args.target
        if not 0 <= self.target < num_classes:
            parser.error(f'--target must be -1 or between 0 and {num_classes - 1}')

    def label(self, label):
        return torch.full_like(label, self.target)

    def skip(self, label, args):
        return label.item() == self.target and (args.skip_same_target or args.only_success)

    def successful(self, prediction, label):
        return prediction == self.target

    def expectation(self, classes, label):
        return classes[self.target]


def select(args, parser, num_classes):
    policy = Untargeted if args.target == -1 else Targeted
    return policy(args, parser, num_classes)

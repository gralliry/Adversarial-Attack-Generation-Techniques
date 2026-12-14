if __package__:
    from ._common import run
    from ._targeting import Untargeted
else:
    from _common import run
    from _targeting import Untargeted


NAME = "DEEPFOOL"


def add_arguments(parser):
    parser.add_argument('--overshoot', type=float, default=0.01)
    parser.add_argument('--iters', type=int, default=10)


def create(model, device, args):
    from attack import DeepFool

    return DeepFool(model=model, device=device,
                    overshoot=getattr(args, 'overshoot', 0.01),
                    iters=getattr(args, 'iters', 10))


def main():
    run(NAME, add_arguments, create, Untargeted)


if __name__ == '__main__':
    main()

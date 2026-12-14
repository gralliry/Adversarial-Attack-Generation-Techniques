if __package__:
    from ._common import run
    from ._targeting import select
else:
    from _common import run
    from _targeting import select

from attack import FGSM


def add_arguments(parser):
    parser.add_argument('-t', '--target', type=int, default=-1,
                        help='Target class index, or -1 for untargeted')
    parser.add_argument('-sst', '--skip_same_target', action='store_true',
                        help='Skip samples whose true class equals the targeted class')
    parser.add_argument('--epsilon', type=float, default=0.01,
                        help='Maximum perturbation magnitude')


def create_attacker(model, device, args):
    return FGSM(model=model, device=device, is_targeted=args.target != -1,
                epsilon=args.epsilon)


def main():
    run('FGSM', add_arguments, create_attacker, select)


if __name__ == '__main__':
    main()

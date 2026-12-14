if __package__:
    from ._common import run
    from ._targeting import select
else:
    from _common import run
    from _targeting import select

from attack import IFGSM


def add_arguments(parser):
    parser.add_argument('-t', '--target', type=int, default=-1,
                        help='Target class index, or -1 for untargeted')
    parser.add_argument('-sst', '--skip_same_target', action='store_true',
                        help='Skip samples whose true class equals the targeted class')
    parser.add_argument('--epsilon', type=float, default=0.001,
                        help='Maximum perturbation magnitude')
    parser.add_argument('--alpha', type=float, default=0.01,
                        help='Step size')
    parser.add_argument('--iters', type=int, default=15,
                        help='Number of iterations')


def create_attacker(model, device, args):
    return IFGSM(model=model, device=device, is_targeted=args.target != -1,
                  epsilon=args.epsilon, alpha=args.alpha, iters=args.iters)


def main():
    run('I-FGSM', add_arguments, create_attacker, select)


if __name__ == '__main__':
    main()

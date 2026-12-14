if __package__:
    from ._common import run
    from ._targeting import select
else:
    from _common import run
    from _targeting import select

from attack import LBFGS

NAME = "L-BFGS"


def add_arguments(parser):
    parser.add_argument('-t', '--target', type=int, default=-1,
                        help='Target class index, or -1 for untargeted')
    parser.add_argument('-sst', '--skip_same_target', action='store_true',
                        help='Skip samples whose true class equals the targeted class')
    parser.add_argument('--epsilon', type=float, default=0.01)
    parser.add_argument('--alpha', type=float, default=0.1)
    parser.add_argument('--iters', type=int, default=10)
    parser.add_argument('--lr', type=float, default=0.001)


def create_attacker(model, device, args):
    return LBFGS(model=model, device=device, is_targeted=getattr(args, 'target', -1) != -1,
                  epsilon=getattr(args, 'epsilon', 0.01), alpha=getattr(args, 'alpha', 0.1),
                  iters=getattr(args, 'iters', 10), lr=getattr(args, 'lr', 0.001))


create = create_attacker


def main():
    run(NAME, add_arguments, create_attacker, select)


if __name__ == '__main__':
    main()

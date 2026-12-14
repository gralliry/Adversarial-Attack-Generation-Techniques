if __package__:
    from ._common import run
    from ._targeting import select
else:
    from _common import run
    from _targeting import select

from attack import CW

NAME = "CW"


def add_arguments(parser):
    parser.add_argument('-t', '--target', type=int, default=-1,
                        help='Target class index, or -1 for untargeted')
    parser.add_argument('-sst', '--skip_same_target', action='store_true',
                        help='Skip samples whose true class equals the targeted class')
    parser.add_argument('--c', type=float, default=1)
    parser.add_argument('--kappa', type=float, default=1)
    parser.add_argument('--steps', type=int, default=50)
    parser.add_argument('--lr', type=float, default=0.01)


def create_attacker(model, device, args):
    return CW(model=model, device=device, is_targeted=getattr(args, 'target', -1) != -1,
              c=getattr(args, 'c', 1), kappa=getattr(args, 'kappa', 1),
              steps=getattr(args, 'steps', 50), lr=getattr(args, 'lr', 0.01))


create = create_attacker


def main():
    run(NAME, add_arguments, create_attacker, select)


if __name__ == '__main__':
    main()

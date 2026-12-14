if __package__:
    from ._common import run
    from ._targeting import select
else:
    from _common import run
    from _targeting import select

from attack import JSMA

NAME = "JSMA"


def add_arguments(parser):
    parser.add_argument('-t', '--target', type=int, default=-1,
                        help='Target class index; specify this for JSMA')
    parser.add_argument('-sst', '--skip_same_target', action='store_true',
                        help='Skip samples whose true class equals the targeted class')
    parser.add_argument('--theta', type=float, default=0.05)
    parser.add_argument('--gamma', type=float, default=0.1)
    parser.add_argument('--single-loop', action='store_true',
                        help='Use the faster pair search that requires more memory')


def create_attacker(model, device, args):
    return JSMA(model=model, device=device, theta=getattr(args, 'theta', 0.05),
                gamma=getattr(args, 'gamma', 0.1), single_loop=args.single_loop)


create = create_attacker


def main():
    run(NAME, add_arguments, create_attacker, select)


if __name__ == '__main__':
    main()

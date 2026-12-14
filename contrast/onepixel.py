if __package__:
    from ._common import run
    from ._targeting import select
else:
    from _common import run
    from _targeting import select


NAME = "ONE-PIXEL"


def add_arguments(parser):
    parser.add_argument('-t', '--target', type=int, default=-1,
                        help='Target class index, or -1 for untargeted')
    parser.add_argument('-sst', '--skip_same_target', action='store_true',
                        help='Skip samples whose true class equals the targeted class')
    parser.add_argument('--pixels-size', type=int, default=100)
    parser.add_argument('--iters', type=int, default=15)
    parser.add_argument('--cr', type=float, default=0.75)
    parser.add_argument('--factor', type=float, default=0.5)
    parser.add_argument('--pixels-changed', type=int, default=1)


def create(model, device, args):
    from attack import ONEPIXEL

    return ONEPIXEL(model=model, device=device,
                     is_targeted=getattr(args, 'target', -1) != -1,
                     pixels_size=getattr(args, 'pixels_size', 100),
                     iters=getattr(args, 'iters', 15),
                     cr=getattr(args, 'cr', 0.75),
                     factor=getattr(args, 'factor', 0.5),
                     pixels_changed=getattr(args, 'pixels_changed', 1))


def main():
    run(NAME, add_arguments, create, select)


if __name__ == '__main__':
    main()

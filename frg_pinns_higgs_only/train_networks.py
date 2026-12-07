import argparse

import hyperparams as hp
from perturbation import config_params as physics


def parse_block_range(value):
    try:
        start, end = map(int, value.split('-'))
    except ValueError:
        raise argparse.ArgumentTypeError("use a block range such as 0-2") from None

    return start, end


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=['rho'])
    parser.add_argument('--epochs', type=int, default=6000,
                        help='training epochs per time block (default: %(default)s)')
    parser.add_argument('--n-rho-blocks', type=int, default=hp.DEFAULT_RHO_BLOCKS,
                        help='number of field blocks along rho (default: %(default)s)')
    parser.add_argument('--rho-blocks', type=parse_block_range, default=None,
                        help='contiguous rho block range to train (default: all field blocks)')
    parser.add_argument('--tag', default='default', help='output directory suffix: data_UV_<tag>/')
    parser.add_argument('--k-ir', type=float, default=150., help='FRG endpoint in GeV (CW matching stays at 150 GeV)')
    parser.add_argument('--temperature', type=float, default=physics.T_RAW, help='temperature in GeV')
    parser.add_argument('--truncation', choices=('lpa', 'lpa-prime'), default=hp.truncation)
    parser.add_argument('--t-sampling', choices=('uniform', 'mixed'), default=hp.t_sampling,
                        help='RG-time sampling for the PDE loss (default: %(default)s)')
    parser.add_argument('--device', default=hp.device, help='PyTorch device, e.g. cuda, cuda:1 or cpu')
    parser.add_argument('--no-loss-ext', action='store_true',
                        help='Compatibility option. The matched solver already omits the legacy penalties.')
    args = parser.parse_args()

    if args.epochs < 1 or int(args.epochs*hp.epoch_1to2) < 1:
        parser.error("--epochs must give at least one epoch in each time block")
    rho_blocks = None
    if args.rho_blocks is not None:
        start, end = args.rho_blocks
        if not 0 <= start <= end < args.n_rho_blocks:
            parser.error(f"--rho-blocks must be within 0-{args.n_rho_blocks - 1}")
        rho_blocks = range(start, end + 1)
    try:
        from running_couplings import configure_run

        configure_run(args.k_ir, args.temperature, rho_block_count=args.n_rho_blocks)
    except ValueError as exc:
        parser.error(str(exc))
    hp.device = args.device
    hp.truncation = args.truncation
    hp.t_sampling = args.t_sampling

    import singlet_UV_rho_2D as singlet_UV

    singlet_UV.train(args.epochs, rho_blocks=rho_blocks, tag=args.tag)


if __name__ == '__main__':
    main()

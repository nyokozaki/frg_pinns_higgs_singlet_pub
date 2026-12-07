"""Train the two-field PINN with spatial-Litim UV matching."""
import argparse
from pathlib import Path

import hyperparams as hp


def parse_block_range(s):
    try:
        start, end = s.split('-')
        start = int(start)
        end = int(end)
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"invalid block range: {s!r}. Use format like 0-4"
        )

    if start > end:
        raise argparse.ArgumentTypeError(
            f"invalid block range: {s!r}. start must be <= end"
        )

    return range(start, end + 1)


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('mode', choices=['2D'])
parser.add_argument('--epochs', type=int, default=6000,
                    help='training epochs per time block (default: %(default)s)')
parser.add_argument('--pretrain-epochs', type=int,
                    help='perturbative pretraining steps per time block, round 1 (default: 0)')
parser.add_argument('--continue-from', type=Path,
                    help='start additional round-1 FRG training from saved model weights')
parser.add_argument('--continue-lr', type=float,
                    help='peak learning rate for additional FRG training (default: 3e-5)')

parser.add_argument('--n-rho-blocks', type=int,
                    help='number of rho field blocks in 2D mode (default: 3)')
parser.add_argument('--n-sigma-blocks', type=int,
                    help='number of sigma field blocks in 2D mode (default: 3)')
parser.add_argument('--rho-blocks', type=parse_block_range,
                    help='contiguous rho block range to train (default: all blocks)')
parser.add_argument('--sigma-blocks', type=parse_block_range,
                    help='contiguous sigma block range to train (default: all blocks)')

parser.add_argument('--round', type=int, choices=[1, 2], default=1,
                    help='2D mode only: 1 = normal left/bottom-only sweep; '
                         '2 = second smoothing pass that warm-starts from a completed round-1 '
                         'grid and also enforces right/top interface continuity, writing to a '
                         'separate directory.')
parser.add_argument('--src-dir', type=str, default=None,
                    help='2D mode with --round 2 only: directory to warm-start from and to read '
                         'right/top neighbor models from (default: corresponding Litim round-1 run).')
parser.add_argument('--out-dir', type=str, default=None,
                    help='2D run directory (default: derived from temperature, truncation and round).')
parser.add_argument('--k-ir', type=float, default=None,
                    help='2D mode FRG endpoint in GeV (CW matching stays at 150 GeV).')
parser.add_argument('--temperature', type=float, default=None,
                    help='2D mode temperature in GeV (default: perturbation/config_params.py).')
parser.add_argument('--truncation', choices=['lpa', 'lpa-prime'], default=None,
                    help='2D mode truncation (default: lpa-prime).')
parser.add_argument('--t-sampling', choices=['mixed', 'uniform'], default=None,
                    help='2D mode RG-time sampling for the PDE loss (default: mixed).')
parser.add_argument('--device', default=hp.device, help='PyTorch device, e.g. cpu or cuda.')

args = parser.parse_args()
if args.src_dir is not None and args.round != 2:
    parser.error('--src-dir requires --round 2')
if args.pretrain_epochs is not None and args.round != 1:
    parser.error('--pretrain-epochs requires --round 1')
if args.continue_from is not None and (args.round != 1 or args.pretrain_epochs is not None):
    parser.error('--continue-from requires round 1 and uses the existing pretraining settings')
if args.continue_lr is not None and args.continue_from is None:
    parser.error('--continue-lr requires --continue-from')
pretrain_only = args.epochs == 0 and (args.pretrain_epochs or 0) > 0
if not pretrain_only and (args.epochs < 1 or
                         (args.continue_from is None and int(args.epochs * hp.epoch_1to2) < 1)):
    parser.error('--epochs must give at least one FRG epoch in each time block '
                 'or be zero when running pretraining only')
hp.device = args.device

import singlet_UV_rho_2D as singlet_UV
from litim_matching import LitimMatching

try:
    source_dir = args.continue_from or args.src_dir
    defaults = LitimMatching() if source_dir is None else LitimMatching.load(source_dir)
    if defaults is None:
        raise ValueError(f'{source_dir} requires litim_settings.json')
    matching = LitimMatching(
        temperature=defaults.temperature if args.temperature is None else args.temperature,
        truncation=args.truncation or defaults.truncation,
        k_ir=defaults.k_ir if args.k_ir is None else args.k_ir,
        n_rho_blocks=defaults.n_rho_blocks if args.n_rho_blocks is None else args.n_rho_blocks,
        n_sigma_blocks=defaults.n_sigma_blocks if args.n_sigma_blocks is None else args.n_sigma_blocks,
        t_sampling=args.t_sampling or defaults.t_sampling,
        pretrain_epochs=defaults.pretrain_epochs if args.pretrain_epochs is None else args.pretrain_epochs,
    )
    if source_dir is not None and matching != defaults:
        raise ValueError(f'the run must use the Litim settings in {source_dir}')
except (ValueError, OSError, TypeError) as exc:
    parser.error(str(exc))
for label, blocks, count in (('rho', args.rho_blocks, matching.n_rho_blocks),
                             ('sigma', args.sigma_blocks, matching.n_sigma_blocks)):
    if blocks is not None and not 0 <= blocks.start < blocks.stop <= count:
        parser.error(f'--{label}-blocks must be between 0 and {count - 1}')

try:
    if args.continue_from is not None:
        singlet_UV.continue_rho_sigma(
            args.continue_from, args.epochs, rho_blocks=args.rho_blocks, sigma_blocks=args.sigma_blocks,
            matching=matching, out_dir=args.out_dir,
            base_lr=3e-5 if args.continue_lr is None else args.continue_lr,
        )
    elif args.round == 1:
        singlet_UV.train_rho_sigma(
            args.epochs, rho_blocks=args.rho_blocks, sigma_blocks=args.sigma_blocks,
            matching=matching, out_dir=args.out_dir,
        )
    else:
        singlet_UV.train_rho_sigma_round2(
            args.epochs, rho_blocks=args.rho_blocks, sigma_blocks=args.sigma_blocks,
            src_dir=args.src_dir, out_dir=args.out_dir, matching=matching,
        )
except (ValueError, OSError) as exc:
    parser.error(str(exc))

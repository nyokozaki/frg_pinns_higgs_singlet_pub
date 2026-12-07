w_pde = 1.0
w_consist = 1.0
w_bc1 = 1.0
w_bc2 = 1.0
w_bc1_diff2 = 0
w_bc2_diff2 = 0
w_weak = 0
#w_overlap = 1e-3
w_overlap = 5e-2
truncation = "lpa-prime"
t_sampling = "uniform"
epoch_1to2 = 1.0 # for the first block of t
#eta_min = 3e-8
#eta_min = 5e-6 # learning rate is going down to this value
eta_min = 1e-5 # learning rate is going down to this value
skip_2nd = False # skip 2nd block for optuna
non_resume = False
#non_resume = True 
device = "cuda"
#device = "cpu"

DEFAULT_RHO_BLOCKS = 3


def configure_domain(field_scale, t_end, *, rho_block_count=DEFAULT_RHO_BLOCKS):
    global rho_max, rho_overlap, d_rho, t_blocks, n_rho_blocks
    if not isinstance(rho_block_count, int) or rho_block_count < 1:
        raise ValueError("rho block count must be a positive integer")
    if rho_block_count > 1.75 / 0.02:
        raise ValueError("rho block width must be at least the overlap width")
    n_rho_blocks = rho_block_count
    rho_max = 1.75 * field_scale
    rho_overlap = 0.02 * field_scale
    d_rho = rho_max / n_rho_blocks
    midpoint = t_end / 2
    t_blocks = ((midpoint, 0.0), (t_end, midpoint))


configure_domain(1.0, -2.0)


def rho_bounds(index):
    right = (index + 1)*d_rho
    if index < n_rho_blocks - 1:
        right += rho_overlap
    return index*d_rho, right

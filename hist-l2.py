"""l2 error of GM vs. GPM on DP-hist (Table 4 of the paper).

For each repetition, a random histogram over `num_bins` bins is perturbed by
the authentic Gaussian mechanism (GM) and by the Gaussian pancake mechanism
(GPM, with a fresh secret direction w), and the l2 error ||y - q(D)|| of both
outputs is recorded. The reported values are root-mean-square errors over all
repetitions, alongside the theoretical expectation sigma * sqrt(d) of GM.

Output (one CSV row, matching logs/l2.csv):
    dim,beta,gamma,sigma,eps,delta,expect,gm,gpm
"""
import argparse
import math

import torch

from utils import *

parser = argparse.ArgumentParser(description='l2 error of GM and GPM on DP-Histogram')
parser.add_argument('--epsilon', type=float, required=True, help='Epsilon parameter of the authentic GM')
parser.add_argument('--delta', type=float, required=True, help='Delta parameter of the authentic GM')
parser.add_argument('--beta', type=float, required=True, help='Beta parameter of GPM')
parser.add_argument('--gamma', type=float, help='Gamma parameter of GPM (default: 2 * sqrt(num_bins))')
parser.add_argument('--num_records', type=int, required=True, help='Number of records in the dataset')
parser.add_argument('--num_bins', type=int, required=True, help='Number of bins in the histogram (= d)')
parser.add_argument('--repeat', type=int, default=1000, help='Number of repetitions')
parser.add_argument('--device', type=str, default='cuda:0', help='Device to use for computation')

if __name__ == "__main__":
    args = parser.parse_args()
    if args.gamma is None:
        args.gamma = 2 * math.sqrt(args.num_bins)
    elif args.gamma < 2 * math.sqrt(args.num_bins):
        raise ValueError("Gamma must be greater than 2 * sqrt(num_bins)")

    sensitivity = 1
    sigma = get_sigma(args.epsilon, args.delta, sensitivity)
    device = torch.device(args.device)

    gm_l2_sq, gpm_l2_sq = 0.0, 0.0
    for _ in range(args.repeat):
        records = torch.randint(0, args.num_bins, (args.num_records,), dtype=torch.float64)
        hist = torch.histogram(records, bins=args.num_bins, range=(-0.5, args.num_bins - 0.5))[0].to(device)
        w_unnormalized = torch.randn(args.num_bins, dtype=torch.float64, device=device)

        y_gm = GM(hist, sigma)
        y_gpm = GPM(hist, w_unnormalized, sigma, args.beta, args.gamma)

        gm_l2_sq += torch.norm(y_gm - hist, p=2, dtype=torch.float64).item() ** 2
        gpm_l2_sq += torch.norm(y_gpm - hist, p=2, dtype=torch.float64).item() ** 2

    expect = sigma * math.sqrt(args.num_bins)
    gm_l2 = math.sqrt(gm_l2_sq / args.repeat)
    gpm_l2 = math.sqrt(gpm_l2_sq / args.repeat)
    print(f'{args.num_bins},{args.beta},{args.gamma},{sigma},{args.epsilon},{args.delta},{expect},{gm_l2},{gpm_l2}')

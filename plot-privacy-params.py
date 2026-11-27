import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from theoretical_utils import *
import os

PLOT_DIR = os.environ.get('PLOT_DIR', 'plots')
os.makedirs(PLOT_DIR, exist_ok=True)


sns.set_palette('bright')  # or 'deep', 'bright', etc.
sns.set_style('whitegrid')  # or 'darkgrid', 'white', 'dark', etc.

# ---- Font Size Settings ----
plt.rcParams.update({
    'font.size': 30,            # base font size
    'axes.labelsize': 35,       # x/y labels
    'axes.titlesize': 35,
    'xtick.labelsize': 30,
    'ytick.labelsize': 30,
    'legend.fontsize': 35,
    'figure.titlesize': 40,
    'mathtext.fontset': 'stix',
    'font.family': 'serif',
    'font.serif': ['Times New Roman'],
})

def plot_comp(ax, sensitivity, sigma, beta, gamma):
    """
    Plot the Gaussian mechanism epsilon values.
    """
    delta_vals = np.logspace(-15, -1, 500)
    comp_epsilon_vals = np.zeros_like(delta_vals)
    pancake_epsilon_lbs = np.zeros_like(delta_vals)
    pancake_epsilon_ubs = np.zeros_like(delta_vals)
    
    for i, delta in enumerate(delta_vals):
        comp_epsilon_vals[i] = get_comp_epsilon(sensitivity, sigma, delta)
        pancake_epsilon_lbs[i] = get_pancake_epsilon_low(sensitivity, sigma, beta, gamma, delta)
        pancake_epsilon_ubs[i] = get_pancake_epsilon_up(sensitivity, sigma, beta, gamma, delta)

    sns.lineplot(x=delta_vals, y=comp_epsilon_vals, label='GM Upper Bound', ax=ax, linestyle='-', linewidth=5)
    sns.lineplot(x=delta_vals, y=pancake_epsilon_lbs, label='GPM Lower Bound', ax=ax, linestyle='--', linewidth=5)
    sns.lineplot(x=delta_vals, y=pancake_epsilon_ubs, label='GPM Upper Bound', ax=ax, linestyle=':', linewidth=5)

    
    ax.set_xscale('log')
    ax.set_yscale('log')
    
    # Remove per-subplot legends
    try:
        ax.legend_.remove()
    except AttributeError:
        pass

def scientific_to_latex(sci_str):
    """
    Convert a scientific notation string to LaTeX format.
    E.g., '1.23e-04' -> '1.23 \\times 10^{-4}'
    """
    base, exponent = sci_str.split('e')
    if base == '1':
        return r'10^{' + str(int(exponent)) + r'}'
    else:
        return NotImplemented

if __name__ == "__main__":
    # Set parameters
    sensitivity = 1
    sigma_list = [.25, 1, 4, 16, 64]
    beta_list = ['1e-3', '1e-5']
    gamma_list = ['1e2', '1e4']
    beta_gamma_pairs = [(beta, gamma) for beta in beta_list for gamma in gamma_list]

    # Create subplots
    fig, axs = plt.subplots(4, 5, figsize=(32, 18), sharex=True, sharey=True)

    for i, (beta, gamma) in enumerate(beta_gamma_pairs):
        for j, sigma in enumerate(sigma_list):
            ax = axs[i, j]
            plot_comp(ax, sensitivity, sigma, float(beta), float(gamma))

            if j == 0:
                ax.set_ylabel(f"$\epsilon$\n$\\left(\\beta={scientific_to_latex(beta)}, \\gamma={scientific_to_latex(gamma)}\\right)$")
            if i == len(beta_gamma_pairs) - 1:
                ax.set_xlabel(f"$\delta$\n$\\left(\\sigma={sigma}\\right)$")

    # Add global legend
    handles, labels = axs[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=3, bbox_to_anchor=(0.5, -0.035))

    # Save the figure
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, 'privacy_bound_gaussian.pdf'), format='pdf', bbox_inches='tight')

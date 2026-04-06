import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from collections import defaultdict

ZONES    = [1, 2, 3]          # Zone identifiers
N        = 6                  # Total number of drivers
LAMBDAS  = [10, 7, 4]         # Demand λ_i per zone
COSTS    = [1.0, 0.5, 0.2]    # Operating cost c_i per zone
BETA     = 2.0                # Sensitivity to payoff differences (Rationality)
STEPS    = 5000               # Simulation steps
M        = len(ZONES)

def payoff(lam, k, c):
    """Calculates payoff: u_i(k_i) = λ_i / k_i - c_i (k_i > 0)"""
    if k == 0:
        return float('inf')  # High attraction for empty zones
    return (lam / k) - c

def prob_switch(u_current, u_new, beta):
    """Logistic switching probability: P(i→j) = 1 / (1 + exp(-β * Δu))"""
    delta = u_new - u_current
    return 1.0 / (1.0 + np.exp(-beta * delta))

def stationary_distribution(history, burn_in=500):
    counts = defaultdict(int)
    for state in history[burn_in:]:
        counts[state] += 1
    total = sum(counts.values())
    return {k: v / total for k, v in counts.items()}

def run_simulation(n_steps, beta=BETA, lams = LAMBDAS):
    """Simulates the Markov Chain of driver movements."""
    # Initial state: Balanced distribution (Round-robin)
    state = [0] * M
    for driver in range(N):
        state[driver % M] += 1  
    
    history = [tuple(state)]

    for _ in range(n_steps):
        # Pick a source zone i proportional to the number of drivers there
        probs_i = [state[i] / N for i in range(M)]
        zone_i  = np.random.choice(M, p=probs_i)

        if state[zone_i] == 0:
            history.append(tuple(state))
            continue

        # Pick a destination zone j uniformly from others
        other_zones = [j for j in range(M) if j != zone_i]
        zone_j = np.random.choice(other_zones)

        # Calculate payoffs for the decision
        u_i = payoff(lams[zone_i], state[zone_i],     COSTS[zone_i])
        u_j = payoff(lams[zone_j], state[zone_j] + 1, COSTS[zone_j])

        # Stochastic decision to move
        if np.random.rand() < prob_switch(u_i, u_j, beta):
            state[zone_i] -= 1
            state[zone_j] += 1

        history.append(tuple(state))
    return history

def find_nash_equilibrium():
    """Searches Nash Equilibrium"""
    def states_gen(n, m):
        if m == 1: yield (n,)
        else:
            for k in range(n + 1):
                for rest in states_gen(n - k, m - 1):
                    yield (k,) + rest

    nash = []
    for state in states_gen(N, M):
        is_nash = True
        for i in range(M):
            if state[i] == 0: continue
            u_i = payoff(LAMBDAS[i], state[i], COSTS[i])
            for j in range(M):
                if j == i: continue
                u_j = payoff(LAMBDAS[j], state[j] + 1, COSTS[j])
                if u_j > u_i + 1e-9:
                    is_nash = False
                    break
            if not is_nash: break
        if is_nash: nash.append(state)
    return nash

def plot_simulation(history, nash_states):
    steps_arr = np.arange(len(history))
    k_data = np.array(history)

    fig, axes = plt.subplots(M, 1, figsize=(12, 10), sharex=True)
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c']

    for i in range(M):
        # Plot the stochastic movement
        axes[i].plot(steps_arr, k_data[:, i], color=colors[i], lw=1, alpha=0.7,
                     label=f'Zone {i+1} Actual (λ={LAMBDAS[i]})')
        
        # Plot Nash Equilibrium lines
        for idx, ns in enumerate(nash_states):
            label_text = f"Nash Eq: {ns[i]} drivers" if idx == 0 else None
            axes[i].axhline(ns[i], color='black', ls='--', lw=2.5, alpha=0.9, 
                            label=label_text)

        axes[i].set_ylabel(f'Drivers in Zone {i+1}', fontsize=11)
        axes[i].legend(loc='upper right', frameon=True, shadow=True, fontsize=10)
        axes[i].set_ylim(-0.5, N + 0.5)
        axes[i].grid(True, linestyle=':', alpha=0.6)

    axes[-1].set_xlabel('Time Steps', fontsize=12)
    fig.suptitle(f'Stochastic Markov Chain Dynamics (β={BETA}, N={N})\n'
                 f'Dashed black lines indicate Theoretical Nash Equilibrium', 
                 fontsize=14, fontweight='bold')
    
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    
    # Save the file locally
    filename = "Stochastic_Markov_Chain_Dynamics.png"
    plt.savefig(filename, dpi=200, bbox_inches='tight')
    
def plot_moving_average(history, nash_states):
    """Plots the smooth average to show clear convergence to Nash."""
    k_data = np.array(history)
    moving_avg = np.cumsum(k_data, axis=0) / np.arange(1, len(k_data) + 1)[:, None]
    
    plt.figure(figsize=(12, 6))
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c']
    
    for i in range(M):
        plt.plot(moving_avg[:, i], color=colors[i], lw=2, label=f'Avg Zone {i+1}')
        # Nash lines
        for ns in nash_states:
            plt.axhline(ns[i], color=colors[i], ls='--', alpha=0.5)

    plt.title("Convergence of Average Driver Distribution", fontweight='bold')
    plt.xlabel("Steps")
    plt.ylabel("Average Number of Drivers")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig("Convergence_of_Average_Driver_Distribution.png")
    
def plot_population_heatmap(history, nash_states):
    """
    Visualizes the joint probability distribution of Zone 1 and Zone 2 drivers.
    Shows exactly where the drivers spend the most time, highlighting the Nash.
    """
    k_data = np.array(history)
    k1_counts = k_data[:, 0] # Drivers in Zone 1
    k2_counts = k_data[:, 1] # Drivers in Zone 2
    
    # Create an empty matrix (M+1 by M+1) to count combinations (0 to N drivers)
    heatmap_matrix = np.zeros((N + 1, N + 1))
    
    # Fill matrix with counts from history
    for k1, k2 in zip(k1_counts, k2_counts):
        # Seaborn naturally flips y-axis, we use N-k2 to keep Zone 2 increasing UP
        heatmap_matrix[N - k2, k1] += 1
    
    # Normalize by total steps to get proportions (0 to 1)
    heatmap_matrix = heatmap_matrix / len(history)
    
    # Set up the plot
    plt.figure(figsize=(12, 10))
    
    # Generate heatmap using Seaborn
    ax = sns.heatmap(
        heatmap_matrix, 
        annot=True,          # Show exact proportion values in cells
        fmt=".1%",           # Format annotations as percentages
        cmap="YlGnBu",      
        cbar_kws={'label': 'Proportion of Time Spent in State'},
        xticklabels=np.arange(N + 1), # Axis ticks 0 to N
        yticklabels=np.arange(N, -1, -1), # Y-axis ticks decreasing (N to 0)
        linewidths=.5,       
        linecolor='white'
    )
    
    # Mark the Nash Equilibrium
    # Because of Seaborn indexing, Nash k2 corresponds to matrix index N - k2
    for ns in nash_states:
        # Drawing a prominent square around the Nash combination (k1, k2)
        # Using specific axes coordinates corresponding to our tick labels
        x_start = ns[0] 
        y_start = N - ns[1]
        
        # Draw the rectangle marker directly onto the heatmap axis
        rect = plt.Rectangle(
            (x_start, y_start), 1, 1, 
            fill=False, 
            edgecolor='crimson', 
            lw=4,              
            linestyle='-', 
            label="Nash Equilibrium State"
        )
        ax.add_patch(rect)

    # Title and Labels
    plt.title(
        f"Joint Probability Heatmap: Zone 1 vs Zone 2 Population\n"
        f"Total Drivers N={N}, β={BETA} | Nash Equilibrium (k1, k2) Highlighted", 
        fontweight='bold', fontsize=14
    )
    plt.xlabel('Number of Drivers in Zone 1 ($k_1$)', fontsize=12)
    plt.ylabel('Number of Drivers in Zone 2 ($k_2$)', fontsize=12)
    
    # Legend for the highlighted box
    from matplotlib.lines import Line2D
    custom_lines = [Line2D([0], [0], color='crimson', lw=4, linestyle='-')]
    ax.legend(custom_lines, ['Theoretical Nash Equilibrium'], loc='upper left')

    # Save and show
    plt.tight_layout()
    filename = "Joint_Probability_Heatmap.png"
    plt.savefig(filename, dpi=180)
    
def plot_beta_comparison():
    """Scenario 1: Influence of β on convergence."""
    betas = [0.5, 1.0, 2.0, 5.0]
    fig, axes = plt.subplots(2, 2, figsize=(14, 9), sharex=True, sharey=True)
    axes = axes.flatten()
    colors = ['#2196F3', '#FF5722', '#4CAF50']

    for ax, beta in zip(axes, betas):
        hist = run_simulation(STEPS, beta=beta)
        k = np.array(hist)
        for i in range(M):
            ax.plot(k[:, i], color=colors[i], lw=1.0, alpha=0.8,
                    label=f'Zone {i+1}')
        ax.set_title(f'β = {beta}', fontsize=12, fontweight='bold')
        ax.set_ylim(-0.3, N + 0.3)
        ax.set_xlabel('Time Steps', fontsize=10)
        ax.set_ylabel('Number of Drivers', fontsize=10)
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)

    fig.suptitle('Influence of Parameter β on Dynamics\n(N=6, 3 zones)',
                 fontsize=13, fontweight='bold')
    plt.tight_layout()
    filename = "Influence_of_Parameter_Beta_on_Dynamic.png"
    plt.savefig(filename, dpi=180)
    
def plot_stationary():
    """Scenario 2: Stationary distribution and Nash Equilibrium comparison."""
    nash_states = find_nash_equilibrium()
    hist = run_simulation(STEPS * 4, beta=BETA)
    stat_dist = stationary_distribution(hist, burn_in=1000)

    # Top 10 most frequent states
    top_states = sorted(stat_dist.items(), key=lambda x: -x[1])[:10]
    labels = [str(s) for s, _ in top_states]
    probs  = [p for _, p in top_states]

    fig, ax = plt.subplots(figsize=(12, 6))
    bars = ax.bar(labels, probs, color='#5C6BC0', alpha=0.8, edgecolor='white')

    # Highlight Nash Equilibrium
    for idx, (state, _) in enumerate(top_states):
        if state in nash_states:
            bars[idx].set_color('#FF5722')
            bars[idx].set_alpha(1.0)

    ax.set_xlabel('State (k₁, k₂, k₃)', fontsize=12)
    ax.set_ylabel('Stationary Probability (Empirical)', fontsize=12)
    ax.set_title(f'Markov Chain Stationary Distribution (β={BETA})\n', fontsize=12, fontweight='bold')
    ax.tick_params(axis='x', rotation=35)
    ax.grid(True, axis='y', alpha=0.3)

    # Legend
    from matplotlib.patches import Patch
    legend_elements = [Patch(facecolor='#FF5722', label='Nash Equilibrium'),
                       Patch(facecolor='#5C6BC0', alpha=0.8, label='Other State')]
    ax.legend(handles=legend_elements, fontsize=11)

    plt.tight_layout()
    filename = "Markov_Chain_Stationary_Distribution.png"
    plt.savefig(filename, dpi=180)
    
def plot_payoff_evolution():
    """Scenario 3: Evolution of payoffs over time."""
    hist = run_simulation(STEPS, beta=BETA)
    steps_arr = np.arange(len(hist))
    colors = ['#2196F3', '#FF5722', '#4CAF50']

    payoffs_history = np.array([[payoff(LAMBDAS[i], max(state[i], 1), COSTS[i])
                                  for i in range(M)]
                                 for state in hist])

    fig, ax = plt.subplots(figsize=(12, 5))
    for i in range(M):
        ax.plot(steps_arr, payoffs_history[:, i], color=colors[i], lw=1.2,
                alpha=0.8, label=f'Zone {i+1}')

    ax.set_xlabel('Time Steps', fontsize=12)
    ax.set_ylabel('Payoff u_i(k_i)', fontsize=12)
    ax.set_title(f'Evolution of Payoffs per Zone Over Time (β={BETA})',
                 fontsize=12, fontweight='bold')
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('Evolution_of_Payoffs_per_Zone.png', dpi=150, bbox_inches='tight')
    
def plot_sensitivity():
    """Scenario 4: Sensitivity to demand structure."""
    scenarios = [
        ([10, 7, 4], "Standard Demand (10, 7, 4)"),
        ([10, 10, 10], "Uniform Demand (10, 10, 10)"),
        ([20, 5, 2], "Concentrated Demand (20, 5, 2)"),
        ([5, 8, 12], "Increasing Demand (5, 8, 12)"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(14, 9), sharex=True, sharey=True)
    axes = axes.flatten()
    colors = ['#2196F3', '#FF5722', '#4CAF50']

    for ax, (lams, title) in zip(axes, scenarios):
        hist = run_simulation(STEPS, beta=BETA, lams=lams)
        k = np.array(hist)
        for i in range(M):
            ax.plot(k[:, i], color=colors[i], lw=1.0, alpha=0.8,
                    label=f'Zone {i+1} (λ={lams[i]})')
        ax.set_title(title, fontsize=11, fontweight='bold')
        ax.set_ylim(-0.3, N + 0.3)
        ax.set_xlabel('Time Steps', fontsize=10)
        ax.set_ylabel('Number of Drivers', fontsize=10)
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

    fig.suptitle('Sensitivity Analysis: Impact of Demand Structure\n(N=6, β=2)',
                 fontsize=13, fontweight='bold')
    plt.tight_layout()
    plt.savefig('Sensitivity_Analysis.png', dpi=150, bbox_inches='tight')
    
if __name__ == "__main__":
    print(" STRATEGIC DRIVER DYNAMICS SIMULATION")

    nash_pts = find_nash_equilibrium()
    print(f"\n Computed Nash Equilibrium States: {nash_pts}")

    # Scenarios
    plot_beta_comparison()
    plot_sensitivity()

    # Long-term Analysis
    plot_stationary() 

    # Baseline Simulation & Convergence
    sim_history = run_simulation(STEPS)
    plot_payoff_evolution()
    plot_moving_average(sim_history, nash_pts)

    # Visual Density
    plot_simulation(sim_history, nash_pts)
    plot_population_heatmap(sim_history, nash_pts)

    print("\nAll analytical reports generated successfully.")


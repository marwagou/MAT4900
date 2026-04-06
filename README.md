# MAT4900: Strategic Driver Relocation Simulation

This project implements a **Stochastic Discrete-Time Markov Chain** simulation to model the strategic relocation of rideshare drivers (e.g., Uber/Lyft) within an urban environment. It explores how individual drivers, motivated by personal profit, reach a collective equilibrium in a city with varying demand and operating costs.

## Core Features

* **Game Theoretic Framework**: Finds the **Nash Equilibrium** where no driver can increase their utility by unilaterally changing zones.
* **Stochastic Decision Modeling**: Uses a **Logit Response** rule to simulate **bounded rationality**, where the probability of a driver switching zones is proportional to the potential gain in payoff.
* **Congestion-Aware Payoffs**: Utility is calculated based on the ratio of demand ($\lambda$) to the number of drivers ($k$) in a zone, minus operating costs ($c$).
* **Comprehensive Visualization**: Generates a suite of analytical reports including:
    * **Time-Series Dynamics**: Tracking real-time driver movement.
    * **Stationary Distribution**: Empirical proof of long-term system stability.
    * **Convergence Analysis**: Moving averages showing the transition from initial noise to steady-state equilibrium.
    * **Population Heatmaps**: 2D density maps of driver distributions.
    * **Sensitivity Analysis**: Comparisons of how rationality ($\beta$) and demand structures impact the system.

## Mathematical Model

### Payoff Function
The utility $u_i$ for a driver in zone $i$ is defined as:
$$u_i(k_i) = \frac{\lambda_i}{k_i} - c_i$$

### Transition Probability
The probability of a driver moving from current zone $i$ to a new zone $j$ is governed by the sensitivity parameter $\beta$:
$$P(i \to j) = \frac{1}{1 + \exp(-\beta(u_j(k_j + 1) - u_i(k_i)))}$$



## Technical Requirements

* **Language**: Python 3.x.
* **Libraries**: `numpy`, `matplotlib`, `seaborn`, and `collections`.
* **Environment**: Designed to run in standard Python environments or virtual environments (PEP 668 compliant).

## Instructions to Run the Code

### 1. Activate Virtual Environment
```bash
source venv/bin/activate
```

### 2. Install Libraries
```bash
pip install -r requirements.txt
# OR
pip3 install -r requirements.txt
```

### 3. Run Simulation via Terminal
```bash
python3 simulation_dynamique_stochastique.py
# OR
python simulation_dynamique_stochastique.py
```
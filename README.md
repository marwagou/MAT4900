# Strategic Allocation of Uber Drivers Across Urban Zones: A Game-Theoretic and Stochastic Analysis

**Authors:** Marwa Goudar, Salma Lamhaid — Department of Mathematics, University of Ottawa  
**Status:** Manuscript under peer review at *SIAM Undergraduate Research Online (SIURO)*

This repository contains the theoretical model and stochastic simulation framework accompanying our paper on multi-agent congestion games in decentralized ridesharing markets. Combining **non-cooperative game theory** with **finite, irreducible, and aperiodic discrete-time Markov chains**, we prove the existence of a unique interior Nash equilibrium threshold and demonstrate that bounded-rationality **logit choice dynamics** concentrate around this theoretical equilibrium in the long run.

---

## Key Theoretical & Empirical Findings

- **Interior Equilibrium Existence & Uniqueness:** Proved via monotonicity of the payoff differential $F(x) = u_1(x) - u_2(n-x)$ ($F'(x) < 0$) and the Intermediate Value Theorem that a unique integer allocation threshold $K \in \{1, \dots, n-1\}$ satisfies $F(K) \ge 0$ and $F(K+1) \le 0$.
- **Ergodic Markov Chain Guarantees:** Demonstrated that under the logit relocation rule ($\beta > 0$), every feasible transition has strictly positive probability and $P(k, k) > 0$, inducing a **finite, irreducible, and aperiodic** Markov chain with a unique stationary distribution $\pi$.
- **Empirical Concentration at Nash Equilibrium:** Across 5,000-step Monte Carlo simulations ($N=6$ drivers, 3 zones, demand $\lambda = (10, 7, 4)$, rationality $\beta = 2.0$), the system spends **~51% of its stationary distribution** directly in the theoretical pure-strategy Nash equilibrium state $(3, 2, 1)$ (and >94% within a single-driver deviation).
- **Endogenous Payoff Equalization:** Verified that stochastic relocation naturally eliminates temporary earnings advantages across occupied zones and adapts dynamically to demand shocks (uniform, concentrated, and inverted demand regimes).

---

## Mathematical Formulation

### 1. Congestion-Aware Zone Payoff
For $m$ urban zones and $n$ drivers with state vector $k = (k_1, \dots, k_m)$ where $\sum_{i=1}^{m} k_i = n$, the individual payoff in zone $i$ with demand potential $\lambda_i > 0$ and operating cost $c_i \ge 0$ is:
$$u_i(k_i) = \frac{\lambda_i}{k_i} - c_i$$

### 2. Logit Choice Relocation Rule
When a randomly selected driver in zone $i$ evaluates moving to zone $j \ne i$, the probability of switching is governed by the inverse noise (rationality) parameter $\beta > 0$:
$$P_{ij}(k) = \frac{1}{1 + \exp\Big(-\beta\big[u_j(k_j + 1) - u_i(k_i)\big]\Big)}$$

### 3. Induced Markov Chain Transition Kernel
For a single-driver transition from state $k$ to adjacent state $k'$ ($k'_i = k_i - 1$, $k'_j = k_j + 1$):
$$P(k, k') = \frac{k_i}{n} \cdot \frac{1}{m - 1} \cdot P_{ij}(k), \qquad P(k, k) = 1 - \sum_{k' \ne k} P(k, k')$$

---

## Visual Results & Diagnostics

The simulation suite generates quantitative diagnostics validating theoretical equilibrium predictions against stochastic trajectories:

- **Stationary Distribution & Joint Density Heatmaps:** Quantifies empirical state occupancy across all $\binom{n+m-1}{m-1}$ configurations, confirming peak probability mass at the Nash equilibrium.
- **Time-Series & Moving-Average Convergence:** Tracks zone occupancy trajectories and long-run running averages stabilizing around $(3, 2, 1)$.
- **Rationality Sensitivity ($\beta \in \{0.5, 1.0, 2.0, 5.0\}$):** Illustrates the phase transition from near-random exploration ($\beta \to 0$) to deterministic best-response dynamics ($\beta \to \infty$).
- **Demand Regime Stress-Testing:** Evaluates equilibrium shifts across Standard $(10,7,4)$, Uniform $(10,10,10)$, Concentrated $(20,5,2)$, and Inverted $(5,8,12)$ demand structures.
- **Payoff Equalization Over Time:** Demonstrates convergence of per-zone driver utilities $u_i(k_i)$ to a shared equilibrium band.

![Stationary Distribution](Markov_Chain_Stationary_Distribution.png)
![Evolution of Payoffs per Zone](Evolution_of_Payoffs_per_Zone.png)

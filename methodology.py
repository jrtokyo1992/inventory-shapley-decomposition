"""Human-readable documentation of the implemented computational pipeline."""
import streamlit as st


def show_methodology():
    st.title('📘 Methodology & Computation')
    st.caption('A detailed guide to the calculations performed by this version of Inventory Decision Attribution.')
    st.info('**Implementation scope:** one SKU, one location, integer-period review/order dates, full receipts, fixed realized demand, and deterministic inventory accounting. The optimization is a retrospective best-found random search, not a proof of global optimality.')

    st.markdown(r'''### Contents
1. [Input data and modeling assumptions](#input-data-and-modeling-assumptions)
2. [Inventory simulation](#inventory-simulation)
3. [Evaluation objective](#evaluation-objective)
4. [Constructing feasible reference policies](#constructing-feasible-reference-policies)
5. [Choosing and weighting benchmarks](#choosing-and-weighting-benchmarks)
6. [Shapley allocation to orders and delays](#shapley-allocation-to-orders-and-delays)
7. [Monte Carlo computation and diagnostics](#monte-carlo-computation-and-diagnostics)
8. [Reading results and worked example](#reading-results-and-worked-example)
9. [Limits and reproducibility](#limits-and-reproducibility)
10. [Inventory policy simulation & evaluation](#inventory-policy-simulation)
''')
    st.divider()
    st.header('1. Input data and modeling assumptions', anchor='input-data-and-modeling-assumptions')
    st.markdown(r'''Upload a **demand file** with `period, demand` and an **orders file** with
`order_id, period, quantity, planned_lead, actual_lead`.

- **Period:** integer time index, beginning at 0; demand observations must cover every period through T−1.
- **Demand:** nonnegative demand per period, assumed to be *true unconstrained demand*. Observed sales alone can underestimate demand during stockouts.
- **Order quantity:** nonnegative integer quantity of each placed order, subject to user-entered per-order minimum and maximum.
- **Lead time:** nonnegative integer periods. An order entered at time t with lead L arrives at the **start** of period t+L, before demand is served.
- **Initial inventory:** starting on-hand stock before period-0 arrivals. The engine also supports an initial pipeline internally, but this version of the UI does not expose it.

The data is held fixed for all counterfactuals. The uploaded optional inventory file is only used to **reconcile** the simulated historical trajectory; it does not change demand, arrivals, or optimization. No orders arrive partially, and no backorders are carried over. Demand not filled during its period is lost.''')
    st.header('2. Inventory simulation', anchor='inventory-simulation')
    st.markdown('Let $D_t$ be demand, $I_{t-1}$ the preceding period\'s ending inventory, and $R_t$ the receipts arriving at the start of period $t$. For order $j$, let $t_j$ denote placement time, $q_j$ its quantity, and $L_j$ its lead.')
    st.latex(r'R_t=\sum_{j:\,t_j+L_j=t}q_j\quad\text{(+ any initial pipeline receipts)}')
    st.latex(r'A_t=I_{t-1}+R_t')
    st.latex(r'S_t=\min(A_t,D_t),\qquad U_t=\max(D_t-A_t,0)')
    st.latex(r'I_t=\max(A_t-D_t,0),\qquad Z_t=\mathbf{1}\{U_t>0\}')
    st.markdown('The simulator records opening stock, receipts, demand, fulfilled demand, lost demand, ending inventory, and a binary stockout indicator each period. Orders arriving after the final period do not affect the evaluation window. Every candidate or Shapley coalition is **re-simulated from the same starting inventory**; the app does not simply edit historical inventory observations.')

    st.header('3. Evaluation objective', anchor='evaluation-objective')
    st.markdown('The user changes the **stockout weight** $w$ in the sidebar. The inventory weight is exactly $1-w$. Lower objective values are preferred.')
    st.latex(r'\mathrm{OOS}=\frac{1}{T}\sum_{t=0}^{T-1} Z_t')
    st.latex(r'\overline{I}=\frac{1}{T}\sum_{t=0}^{T-1}I_t,\qquad \overline{D}=\frac{1}{T}\sum_{t=0}^{T-1}D_t')
    st.latex(r'J(q,L)=w\,\mathrm{OOS}+(1-w)\,\frac{\overline I}{\max(\overline D,10^{-8})}')
    st.markdown(r'''**Important:** OOS is the *fraction of periods with any unmet demand*, not the fraction of units lost. The inventory term is **average ending inventory normalized by average demand**. It is not the amount of inventory above a safety-stock threshold. The denominator floor of $10^{-8}$ avoids division by zero for zero-demand data.

Increasing $w$ emphasizes avoiding stockout periods. With $w=1$ only stockout frequency matters; with $w=0$ only normalized ending inventory matters. There is no separate per-order procurement cost, per-unit shortage cost, or delay penalty in this objective.''')
    st.header('4. Constructing feasible reference policies', anchor='constructing-feasible-reference-policies')
    st.markdown(r'''The app searches for alternative **order-quantity vectors** $q^*=(q^*_1,\dots,q^*_n)$, keeping the uploaded order dates fixed and assuming **planned lead times** for search scoring. It does **not** optimize order dates or lead times.

**Implemented search procedure (`engine.generate_references`):**

1. Start with the observed order vector, clipped to the specified quantity bounds.
2. Add four heuristic starting points: demand summed over an approximate review window; 80% and 120% of that estimate; and a constant quantity based on average demand and the review interval. The interval is the median difference between order dates (or 4 for one order).
3. Generate the specified number of random proposals using three mechanisms: perturb observed quantities, perturb demand-based quantities, or sample uniformly within the allowable range.
4. Round all proposals to integers, clip each quantity to `[q_min, q_max]`, remove duplicate vectors, and compute $J(q, L^{planned})$ for every unique candidate.
5. Sort candidates by objective value (ascending) and **retain the top `max(K, 8)`** candidates, where $K$ is the requested number of final benchmarks.

This is **random search with heuristic seeds**, not a genetic algorithm, dynamic programming solution, or exhaustive optimizer. A candidate is feasible with respect to the *implemented per-order bounds*. Aggregate capacity, storage capacity, supplier allocation, minimum order multiples, and multi-location coupling are not implemented. Thus, “optimal” in dashboard descriptions means *best found among the searched candidates*.''')
    st.latex(r'\mathcal C_{best}=\operatorname{Top}_{\max(K,8)}\left\{J(q,L^{planned}):q\in\mathcal C\right\}')
    st.header('5. Choosing and weighting benchmarks', anchor='choosing-and-weighting-benchmarks')
    st.markdown(r'''**Selection is not simply the top K lowest-loss candidates.** The engine first retains the best-performing candidate shortlist, then selects the **K closest to observed quantities** by normalized Euclidean distance. The distance exponent is fixed at 2 in the current UI.''')
    st.latex(r'd(q,q^{obs})=\left[\sum_{j=1}^{n}\left|\frac{q_j-q^{obs}_j}{\max(1,|q^{obs}_j|)}\right|^2\right]^{1/2}')
    st.markdown(r'''Two weighting options are available:

- **`simple`:** each selected reference has weight $1/K$.
- **`distance`:** references closer to observed orders receive larger weights via inverse distance. A small stabilizer $10^{-6}$ is added to distance before inversion.

Weights sum to 1. This produces a **mixture of reference scenarios**, not a single policy built by rounding a weighted-average order vector.''')
    st.latex(r'\omega_k=\frac{(d_k+10^{-6})^{-1}}{\sum_{h=1}^{K}(d_h+10^{-6})^{-1}}\quad\text{(distance weighting)}')
    st.latex(r'J_{ref}=\sum_{k=1}^K\omega_k J(q^{(k)},L^{planned})')
    st.markdown('Because $J$ is nonlinear, averaging reference **scores** is generally not equivalent to evaluating a weighted-average quantity vector. The app deliberately uses the weighted average of the *separately evaluated* reference losses.')

    st.header('6. Shapley allocation to orders and delays', anchor='shapley-allocation-to-orders-and-delays')
    st.markdown(r'''The observed endpoint is $J(q^{obs},L^{actual})$. A Shapley **player** is either (a) one order decision that differs from a selected reference in at least one benchmark, or (b) one delivery lead-time deviation, if **Attribute delivery deviations** is checked.

For each selected reference $k$, define a coalition $S$ of factors already corrected. The coalition scenario replaces:

- $q_j^{obs}$ by $q_j^{(k)}$ if its **Order j** player belongs to $S$;
- $L_j^{actual}$ by $L_j^{planned}$ if its **Delay j** player belongs to $S$;
- all other factors remain at observed values.

The same realized demand and simulation rules apply in every coalition. This retains nonlinear interactions between order timing, arrival timing, stockouts, and ending inventory. A “delay” player means a **lead-time deviation from the plan**, including an early arrival, not necessarily a positive late delay.''')
    st.latex(r'v_k(S)=J\big(q^{(k,S)},L^{(S)}\big)')
    st.latex(r'\phi_{j,k}=\sum_{S\subseteq N\setminus\{j\}}\frac{|S|!(|N|-|S|-1)!}{|N|!}\left[v_k(S\cup\{j\})-v_k(S)\right]')
    st.markdown(r'The mathematical $\phi$ is a **change in loss** when a factor is corrected. The dashboard reports its negative, called *contribution to improvement*:')
    st.latex(r'C_j=-\sum_{k=1}^{K}\omega_k\phi_{j,k}')
    st.markdown(r'''**Positive** contribution: correcting the factor tends to reduce the objective, accounting for interactions. **Negative** contribution: correcting the factor tends to increase the objective. Both signs can occur even when the total scenario improves.

**If delay attribution is enabled:** all differing delays and order quantities are eligible players, so the full coalition for reference $k$ reaches $(q^{(k)},L^{planned})$.

**If delay attribution is disabled:** only order changes are players, and delays remain **actual**, including at the full coalition. The Shapley target is then $J(q^{obs},L^{actual})-\sum_k\omega_k J(q^{(k)},L^{actual})$, **not** the separate dashboard reference KPI evaluated under planned delays. The app displays a warning in this case.''')

    st.header('7. Monte Carlo computation and diagnostics', anchor='monte-carlo-computation-and-diagnostics')
    st.markdown(r'''**Monte Carlo mode (default).** For every reference, the engine draws $M$ random permutations of the changing players. It walks through each permutation from the empty coalition, adding one correction at a time, and records the change in loss caused by each addition. It also evaluates the **reverse permutation** and averages the two (antithetic pairing). The $M$ pair-averaged contributions produce a per-factor estimate and a standard error.''')
    st.latex(r'\widehat\phi_{j,k}=\frac{1}{M}\sum_{m=1}^M\frac{\Delta_{j,k,m}^{forward}+\Delta_{j,k,m}^{reverse}}{2}')
    st.latex(r'\widehat{SE}_{j,k}=\frac{\mathrm{sd}(\Delta_{j,k,1}^{pair},\ldots,\Delta_{j,k,M}^{pair})}{\sqrt M}')
    st.markdown(r'''The code combines benchmark standard errors as $\sqrt{\sum_k(\omega_k\widehat{SE}_{j,k})^2}$. This treats the benchmark estimates as independent conditional on the selected references. These are **Monte Carlo sampling errors**, not confidence intervals for real-world causal effects or uncertainty from input data.

**Exact mode:** for at most **10 changing players**, compute the factorial-weighted Shapley sum over all subsets, rather than sample permutations. The reported numerical SE is zero because there is no Monte Carlo sampling (not because inputs are known without uncertainty).

**Caching:** within each reference, a coalition's loss is computed once and cached under its bit-mask. Cache-size diagnostics count the number of distinct coalition evaluations summed across references.

**Efficiency audit:** because each permutation telescopes from the observed scenario to its reference endpoint, estimated contributions should sum to the reported Shapley target, up to floating-point error.''')
    st.latex(r'\sum_j C_j\;\approx\;J(q^{obs},L^{actual})-\sum_k\omega_k J(q^{(k)},L^{endpoint})')
    st.markdown('Here $L^{endpoint}=L^{planned}$ when delay attribution is on, and $L^{endpoint}=L^{actual}$ otherwise. The residual displayed in the dashboard is **sum of contributions minus this target**. A small residual verifies accounting consistency but **does not** validate that the reference search found a global optimum.')

    st.header('8. Reading results and worked example', anchor='reading-results-and-worked-example')
    st.markdown(r'''**Illustrative arithmetic (not the app demo output):** Suppose the observed loss is 0.50 and the weighted reference loss is 0.40. A decomposition might attribute an improvement of +0.07 to correcting order quantities and +0.03 to restoring planned lead times. Then $0.07+0.03=0.10=0.50-0.40$. Individual factors can still have negative contributions.

In the actual dashboard:

- **Observed loss:** calculated from the uploaded quantities and actual leads.
- **Weighted reference loss:** average of best-found reference losses scored at planned leads.
- **Observed − reference:** difference between those two displayed KPIs.
- **Attributable improvement:** the endpoint difference *actually used in Shapley*, which differs from the displayed KPI gap if delay attribution is disabled.
- **Factor attribution:** sorted player-level contributions with Monte Carlo SE, order ID, observed quantity, weighted reference quantity, and lead times.
- **Trajectories:** observed stock path plus a separate path for each selected reference; there is no single averaged reference trajectory.
- **Reference table:** one row per reference, including its selection weight, normalized distance, objective score, and individual quantities.
- **Audit table:** per-reference observed/reference endpoint losses, weights, and gaps.''')

    st.header('9. Limits and reproducibility', anchor='limits-and-reproducibility')
    st.markdown(r'''This implementation is a **retrospective what-if attribution tool**. It does not prove causation from an experiment, estimate the demand that would have been observed under different inventory availability, or produce a deployable forward-looking ordering policy. The reference search has hindsight access to the full realized demand series. Delivery timing is changed counterfactually without re-estimating supplier behavior. Parameters are deterministic once inputs and seeds are fixed (candidate search seed 42; Shapley seed 42).

The code is structured as:

- `engine.py` → `simulate`: inventory accounting and objective;
- `engine.py` → `generate_references`: candidate generation and scoring;
- `engine.py` → `select_references`: proximity selection and weights;
- `engine.py` → `allocate`: coalition simulations, Shapley values, standard errors, and audit;
- `app.py` → data input, validation, controls, plots, CSV exports;
- `methodology.py` → this explanatory page.

These explanations describe the **actual Streamlit implementation**, which is a streamlined single-location adaptation of the uploaded research code. Its random search, fixed order dates, delay-player extension, and lack of aggregate-capacity constraints should not be confused with features of a more general mathematical model. For the published research context, see the [Computers article](https://www.mdpi.com/2073-431X/15/6/375).''')
    st.divider()
    st.header('10. Inventory policy simulation & evaluation', anchor='inventory-policy-simulation')
    st.markdown(r"""### Purpose and input
This separate page implements **out-of-sample periodic-review policy evaluation**, rather than the historical Shapley counterfactual analysis described in Sections 1–9. Upload a chronological single-product demand series (`demand`, optionally `period` or regular `date`). The series must represent uncensored demand. Observed sales in a stockout period cannot safely be interpreted as demand without demand recovery.

Set the initial on-hand stock, forecasting context window $W$, lead time $L$, review interval $I$, safety-stock multiplier $\alpha$, and the stockout weight $w$. Choose an initial training length, the length of each test window $H$, the number of test windows $B$, and whether to take the earliest or most recent complete windows. All selected windows are non-overlapping, maintained in chronological order, and forecast models are retrained on expanding historical data before every window. A partial final window is excluded.

### Training and one-step demand prediction
At the start of window $b$, let $s_b$ denote the first test period. The model is fitted only to observations $d_0,\ldots,d_{s_b-1}$. A supervised training example consists of $W$ historical demand observations as features and the immediately following demand as its target:

$$X_i=(d_{i-W},\ldots,d_{i-1}),\qquad y_i=d_i,\quad i=W,\ldots,s_b-1.$$

Supported predictors are the $W$-period moving average, Ridge regression (regularization 10), random forest (80 trees), histogram gradient boosting, and a multilayer perceptron (two hidden layers with sizes 32 and 16). Models with learned parameters are refitted separately for each selected window. The moving average simply averages its current lag window; no model fitting is needed.

For a test-time decision, the one-step predictor uses information available at that time. A recursive multi-step forecast is generated by feeding each forecast back into the lag window until $L+I$ steps are obtained. Negative predictions are clipped to zero. During a test window, only **fulfilled sales** are appended to the lag history, rather than unobserved lost demand; this can cause forecast degradation during stockouts.

### Replenishment rule and time convention
The simulator receives existing pipeline orders at the beginning of a period, serves realized demand, calculates ending on-hand stock $S_t$, and then places an order if the test-relative period $t$ is divisible by $I$. Orders placed at the end of period $t$ arrive at the **start of period $t+L+1$**. This differs from the Shapley module's uploaded order-timestamp convention.

Let $\widehat d_{t+h|t}$ be the recursive forecast and $R_u^{old}$ the receipts from previously placed orders. Project the end-of-$t+L$ net stock as

$$\widehat S_{t+L|t}=S_t+\sum_{u=t+1}^{t+L}R_u^{old}-\sum_{h=1}^{L}\widehat d_{t+h|t}.$$

Then calculate the target demand coverage and nonnegative integer order:

$$T_t=(1+\alpha)\sum_{h=L+1}^{L+I}\widehat d_{t+h|t},$$

$$q_t=\begin{cases}\max\{0,\lceil T_t-\widehat S_{t+L|t}\rceil\},&t\equiv0\pmod I,\\0,&\text{otherwise}.\end{cases}$$

The newly placed order is excluded from the projected stock; previous orders arriving during the projection period are included. The net-stock projection may be negative, whereas the actual inventory is floored at zero (lost sales, no backorders). There are no maximum order limits, partial deliveries, order costs, or random lead-time shocks in this simulation module.

### Forecast accuracy: definitions and interpretation
For observed demand $d_i$ and a one-step forecast $\hat d_i$, define error $e_i=\hat d_i-d_i$. Forecast diagnostics reported **separately for each window**, and summarized across windows, are

$$\operatorname{RMSE}=\sqrt{\frac1n\sum_i e_i^2},\qquad\operatorname{MAE}=\frac1n\sum_i |e_i|,$$

$$\operatorname{WAPE}=\frac{\sum_i|e_i|}{\sum_i d_i},\qquad\operatorname{Bias}=\frac1n\sum_i e_i.$$

WAPE is undefined when the total actual demand is zero; the app reports a missing value in that case. **Training metrics** use in-sample fitted one-step forecasts and true lagged training demand, so they can be optimistic. **Test metrics** use one-step forecasts formed *before* seeing each test period's demand, with the available lag history including prior fulfilled sales. The ordering decisions instead use recursive $L+I$-step forecasts. Consequently one-step errors are a useful diagnostic but do not measure every horizon-specific forecast used by the policy.

### Inventory evolution and evaluation
Let $A_t$ be available inventory after the opening receipt. With realized demand $d_t$, served sales are $F_t=\min(A_t,d_t)$, unmet demand is $U_t=d_t-F_t$, and ending inventory is $S_t=\max(0,A_t-d_t)$. For each test window of length $H$:

$$\operatorname{OOS}=H^{-1}\sum_t\mathbf1\{U_t>0\},\qquad\operatorname{FillRate}=1-\frac{\sum_t U_t}{\sum_t d_t},$$

$$\operatorname{NormInv}=\frac{\frac1H\sum_t S_t}{\max(\frac1H\sum_t d_t,10^{-8})},\qquad J=w\,\operatorname{OOS}+(1-w)\,\operatorname{NormInv}.$$

If all test-period demand equals zero, fill rate is reported as one and normalized inventory uses the denominator floor. Lower $J$ is better. Each backtest window starts from the user-specified initial inventory and an empty order pipeline, so short windows may be affected by restart transients.

### Repeated evaluation and uncertainty
The app generates complete non-overlapping historical windows beginning at the selected initial training threshold. It evaluates the requested **number** of earliest or most recent complete windows, and trains on all data strictly before each window. The results are an empirical distribution **across historical demand regimes**, not independent draws from a known stochastic policy-performance distribution. Common training histories, seasonality, and serial dependence can correlate window outcomes. Therefore displayed means, standard deviations, histograms, and percentiles are descriptive; they are not automatically confidence intervals.

The **Inventory performance distributions** panel adapts to the available sample size: for fewer than 10 backtest windows, it plots each observed performance value as a dot, labeled by run, rather than drawing a visually uninformative histogram. For 10 or more windows, it shows a count histogram using explicit numerical bin intervals. Users can override this with the display selector. Histogram tooltips report the value interval, the number of windows and their run IDs, with dashed mean and median reference lines. These are empirical **descriptive** distributions, not independent samples or forecast uncertainty intervals.

The **Performance over historical test windows** panel uses separate **bar charts** for stockout frequency, normalized average inventory and composite loss. Each chart has its own vertical scale, avoiding the misleading impression of a zero stockout frequency when all three metrics are placed on the same scale. The run selector underneath allows a close examination of any one trajectory and its orders and receipts. If the user changes any simulation settings after running, the app retains the last results with an explicit stale-result warning until the backtest is rerun.

### Practical limitations
This module is a retrospective backtest, not a guarantee of future performance. Demand may change across regimes, and the simulator uses deterministic lead times and full receipts. No policy evaluation on censored sales is reliable unless actual demand is estimated. Short contexts, sparse training windows, and model misspecification can distort forecasts. Policy comparisons should use identical test windows and starting conditions.
""")
    st.success('Use **Navigation → Inventory policy simulation** for the forecasting and backtesting interface, or **Analysis dashboard** for Shapley attribution.')

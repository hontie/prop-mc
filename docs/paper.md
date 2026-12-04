# Trailing Drawdowns as a Boundary-Crossing Problem

**Two-stage survival, consistency drag, and net-EV sizing for futures prop accounts**

hontie, Modeus Lab
December 2026

---

## Abstract

Evaluating a systematic strategy on Sharpe ratio alone misses the binding constraints of funded futures accounts. A trailing drawdown floor, a daily loss limit, a single-day consistency cap, and reset fees turn expected value into a nonlinear function of position scale. `prop-mc` simulates two-stage evaluation and funded payout survival directly from daily USD PnL via i.i.d. or circular block bootstrap in vectorized NumPy, measuring pass probability, ruin rate, consistency delay, joint payout probability, and net expected value across contract scales and cost stress multipliers.

---

## 1. Why Sharpe does not choose contract size

In an unconstrained account, doubling contract size doubles both expected return and standard deviation, leaving Sharpe unchanged. Inside a prop evaluation with profit target $G$, trailing drawdown limit $D$, and evaluation fee $F$, doubling contract size changes the barrier ratio $G / \sigma$ and $D / \sigma$.

When contract size is too small, daily noise barely moves toward $G$, and the account stalls or times out while paying monthly or reset fees. When contract size is too large, two or three routine losing sessions hit $-D$ before drift accumulates, pushing ruin probability sharply higher. Between those two regimes sits a finite net-EV peak that depends on the full distribution of daily PnL (skewness, fat left tails, and multi-day losing streaks), not only its first two moments.

![Net EV sizing frontier](sizing_frontier.png)

## 2. Two-stage accounting

Passing an evaluation pays nothing; in many programs it triggers an activation fee $A$. Real cash flows arrive only after surviving Stage 1 (evaluation) and completing one or more Stage 2 funded payout cycles of target $P$ at trader split $s \in (0, 1]$.

For $M$ simulated paths with $K_i \in \{0, 1, \dots, K_{\max}\}$ funded payouts earned on path $i$:

$$\text{Net EV} = \left(\frac{1}{M}\sum_{i=1}^M K_i\right) P \cdot s - F - \hat{p}_{\text{pass}} \cdot A$$

Separating Stage 1 pass rate $\hat{p}_{\text{pass}}$ from conditional funded payout probability $\hat{p}_{\text{funded} \mid \text{pass}}$ prevents a common accounting mistake: strategies that gamble their way past Stage 1 at high variance often blow up before their first funded payout, producing high pass rates alongside negative net EV.

## 3. EOD trailing floor, DLL, and consistency drag

On day $t$ with realized PnL $x_t$:

1. **Daily loss limit ($L$):** if $x_t \le -L$, `dll_mode="flatten"` clamps realized PnL to $-L$; `dll_mode="breach"` terminates the path immediately.
2. **Drawdown check:** equity updates $E_t = E_{t-1} + x_t^{\text{eff}}$; if $E_t \le B_{t-1}$, the account fails.
3. **EOD trailing floor:** peak equity updates $H_t = \max(H_{t-1}, E_t)$ and the floor advances $B_t = \min(E_0, H_t - D)$, locking at initial balance $E_0$ once $H_t \ge E_0 + D$. In `static` mode, $B_t \equiv E_0 - D$.
4. **Consistency cap ($c$):** an active path passes on day $t \ge t_{\min}$ only when $E_t - E_0 \ge G$ and $\max_{1 \le j \le t} x_j^{\text{eff}} \le c (E_t - E_0)$. Any path that hits $G$ earlier with an oversized winning day stays exposed to drawdown until total profit reaches $\max_j x_j^{\text{eff}} / c$.

## 4. Block bootstrap and cost stress

Daily trading PnL is rarely i.i.d.: volatility regimes cluster, and multi-day drawdowns persist across sessions. Setting `block_size=5` resamples contiguous 5-day circular blocks (Politis and Romano, 1994), preserving short-horizon serial correlation and tail clustering.

`stress_cost_sensitivity` runs the same seed across `1x`, `1.5x`, and `2x` per-day cost drag so traders can see how sensitive their pass rate and net EV are to realistic live slippage.

## 5. Limitations

- Daily-bar simulation models end-of-day trailing floors and daily loss limits, not intrabar unrealized peak-to-valley breaches (live intraday-trailing programs are stricter than EOD-trailing ones).
- Funded payout cycles assume independent daily PnL draws from the historical distribution; regime decay or live execution drift should be audited separately with `auditbacktest`.

## References

- Politis, D. N., and J. P. Romano. 1994. "The Stationary Bootstrap." *Journal of the American Statistical Association* 89 (428): 1303–1313.
- Vince, R. 1992. *The Mathematics of Money Management: Risk Analysis Techniques for Traders*. New York: Wiley.

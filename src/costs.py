"""Transaction-cost and slippage model.

One-way cost in basis points (1 bp = 0.01%) charged on every unit of traded exposure:

    cost_bps_t = fixed_bps + slip_bps * (rv_21_t / REF_VOL)

 * fixed_bps : things that do not depend on market conditions - brokerage, exchange fees, taxes
               (e.g. securities transaction tax), plus the quoted half bid-ask spread in calm markets.
 * slip_bps  : slippage = (a) spread widening and (b) market impact. Both get worse when the market
               is volatile, so we scale it by today's realised volatility relative to a reference of 15%.
               This matters here because a regime strategy trades MOST when volatility is high.
Trading a weight change of 0.4 costs 0.4 * cost_bps_t / 10_000 of capital.

These are ASSUMPTIONS, not measured fills (we have no order-book data). Exact rates for NIFTY
futures / ETFs differ by instrument and broker and change over time, so every scenario is
shown and the break-even cost is reported.
"""
from dataclasses import dataclass
import numpy as np
import pandas as pd

REF_VOL = 0.15


@dataclass(frozen=True)
class CostModel:
    name: str
    fixed_bps: float
    slip_bps: float = 0.0

    def bps(self, rv: pd.Series) -> pd.Series:
        return self.fixed_bps + self.slip_bps * (rv / REF_VOL).clip(lower=0.5, upper=4.0)


SCENARIOS = {
    "zero": CostModel("zero", 0, 0),
    "flat5": CostModel("flat5", 5, 0),            # the brief's low end: 5 bps per side
    "flat10": CostModel("flat10", 10, 0),         # the brief's high end
    "base": CostModel("base", 5, 5),              # 10 bps at 15% vol, 30 bps at 45% vol (cap 4x)
    "stress": CostModel("stress", 8, 12),         # pessimistic: 20 bps calm, ~60+ bps in turmoil
}

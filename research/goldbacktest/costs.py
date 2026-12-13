"""Trading cost model.

Gold scalping lives or dies on costs, so they are a first class part of this
engine rather than a footnote. Three components:

  spread       full bid-ask spread in price units (e.g. 0.25 = 25 cents on XAUUSD)
  slippage     adverse price move per side, in price units
  commission   USD per round turn per 1.0 lot, converted to price units

MT5 exports bars built from BID prices (OTC symbols are bid-built), so the model
is bid-centric:

  long   enters at bid + spread (+ slippage), exits at bid
  short  enters at bid (- slippage), exits at bid + spread

A short's stop and target are therefore reached at a worse bid than the level the
strategy drew, which is what happens on a real account and is deliberately not
smoothed over here.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class CostModel:
    name: str
    spread: float = 0.0
    slippage: float = 0.0
    commission_per_lot: float = 0.0
    contract_size: float = 100.0
    use_file_spread: bool = False

    @property
    def commission_price(self) -> float:
        """Commission expressed in price units per ounce."""
        if self.contract_size <= 0:
            return 0.0
        return self.commission_per_lot / self.contract_size

    @property
    def round_trip_price(self) -> float:
        """Total cost per ounce for a completed trade, price units."""
        return self.spread + 2.0 * self.slippage + self.commission_price

    def spread_at(self, bar_spread_price: float) -> float:
        """Spread to charge on a trade, honouring a per-bar spread column."""
        if self.use_file_spread and bar_spread_price is not None:
            try:
                v = float(bar_spread_price)
            except (TypeError, ValueError):
                return self.spread
            if v == v and v >= 0.0:  # not NaN
                return v
        return self.spread

    def describe(self) -> str:
        bits = []
        if self.use_file_spread:
            bits.append("spread from file (per bar)")
        elif self.spread:
            bits.append(f"spread {self.spread:.2f}")
        else:
            bits.append("spread 0")
        if self.slippage:
            bits.append(f"slippage {self.slippage:.2f}/side")
        if self.commission_per_lot:
            bits.append(f"commission ${self.commission_per_lot:.2f}/lot RT")
        return ", ".join(bits)


def scenario_none() -> CostModel:
    """Frictionless. Useful only as an upper bound on the raw edge."""
    return CostModel(name="no costs", spread=0.0, slippage=0.0, commission_per_lot=0.0)


def scenario_spread(spread: float, contract_size: float, use_file_spread: bool = False) -> CostModel:
    return CostModel(
        name="spread only",
        spread=spread,
        slippage=0.0,
        commission_per_lot=0.0,
        contract_size=contract_size,
        use_file_spread=use_file_spread,
    )


def scenario_realistic(
    spread: float,
    slippage: float,
    commission_per_lot: float,
    contract_size: float,
    use_file_spread: bool = False,
) -> CostModel:
    return CostModel(
        name="spread+slippage+commission",
        spread=spread,
        slippage=slippage,
        commission_per_lot=commission_per_lot,
        contract_size=contract_size,
        use_file_spread=use_file_spread,
    )

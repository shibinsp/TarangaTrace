"""Deterministic, single-instrument synthetic price-time priority simulator.

Prices are integer ticks; conversion to rupees belongs to the caller. Orders
execute at the resting maker's price. This is a development model, not an NSE
feed decoder: it does not implement auctions, hidden orders, exchange-specific
rules, self-trade prevention, network latency, or actual queue reconstruction.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from enum import Enum
from fractions import Fraction
from numbers import Integral


class Side(str, Enum):
    BUY = "BUY"
    SELL = "SELL"


class OrderType(str, Enum):
    LIMIT = "LIMIT"
    MARKET = "MARKET"


@dataclass(frozen=True, slots=True)
class OrderRequest:
    order_id: str
    side: Side | str
    quantity: int
    order_type: OrderType | str = OrderType.LIMIT
    price_ticks: int | None = None


@dataclass(frozen=True, slots=True)
class Trade:
    maker_order_id: str
    taker_order_id: str
    price_ticks: int
    quantity: int
    taker_side: Side


@dataclass(frozen=True, slots=True)
class OrderResult:
    """Submission result; remaining_quantity is the quantity still resting.

The requested quantity equals filled + remaining + cancelled. An unfilled
market remainder is cancelled immediately, so it never appears as remaining.
"""

    order_id: str
    requested_quantity: int
    filled_quantity: int
    remaining_quantity: int
    cancelled_quantity: int
    trades: tuple[Trade, ...]


@dataclass(frozen=True, slots=True)
class RestingOrder:
    order_id: str
    side: Side
    price_ticks: int
    remaining_quantity: int
    sequence: int


@dataclass(slots=True)
class _LiveOrder:
    order_id: str
    side: Side
    price_ticks: int
    remaining_quantity: int
    sequence: int


class MatchingEngine:
    """In-memory synthetic book with FIFO queues and unique lifetime IDs.

    Each instance represents one instrument. Call it serially. Validation is
    completed before changing any state; a rejected request does not consume
    its ID. Accepted IDs cannot be reused even after fills or cancellations.
    Snapshots are immutable or detached copies.
    """

    def __init__(self) -> None:
        self._bids: dict[int, deque[_LiveOrder]] = {}
        self._asks: dict[int, deque[_LiveOrder]] = {}
        self._open: dict[str, _LiveOrder] = {}
        self._seen: set[str] = set()
        self._sequence = 0
        self._trades: list[Trade] = []

    def submit(self, request: OrderRequest) -> OrderResult:
        side, order_type, quantity, price_ticks = self._validate(request)
        self._sequence += 1
        self._seen.add(request.order_id)
        remaining = quantity
        trades: list[Trade] = []
        opposite = self._asks if side is Side.BUY else self._bids

        while remaining and opposite:
            best = min(opposite) if side is Side.BUY else max(opposite)
            if order_type is OrderType.LIMIT:
                assert price_ticks is not None
                if (side is Side.BUY and best > price_ticks) or (
                    side is Side.SELL and best < price_ticks
                ):
                    break
            queue = opposite[best]
            maker = queue[0]
            executed = min(remaining, maker.remaining_quantity)
            trade = Trade(maker.order_id, request.order_id, best, executed, side)
            trades.append(trade)
            self._trades.append(trade)
            remaining -= executed
            maker.remaining_quantity -= executed
            if maker.remaining_quantity == 0:
                queue.popleft()
                del self._open[maker.order_id]
            if not queue:
                del opposite[best]

        cancelled = 0
        if remaining and order_type is OrderType.LIMIT:
            assert price_ticks is not None
            resting = _LiveOrder(
                request.order_id, side, price_ticks, remaining, self._sequence
            )
            own_book = self._bids if side is Side.BUY else self._asks
            own_book.setdefault(price_ticks, deque()).append(resting)
            self._open[request.order_id] = resting
        elif remaining:
            cancelled, remaining = remaining, 0

        return OrderResult(
            order_id=request.order_id,
            requested_quantity=quantity,
            filled_quantity=sum(trade.quantity for trade in trades),
            remaining_quantity=remaining,
            cancelled_quantity=cancelled,
            trades=tuple(trades),
        )

    def cancel(self, order_id: str) -> int:
        """Cancel the open remainder and return its quantity.

        Raises KeyError for an unknown or no-longer-open ID. An unsuccessful
        cancellation leaves the book unchanged.
        """
        if not isinstance(order_id, str):
            raise TypeError("order_id must be a string")
        order = self._open[order_id]
        book = self._bids if order.side is Side.BUY else self._asks
        queue = book[order.price_ticks]
        queue.remove(order)
        if not queue:
            del book[order.price_ticks]
        del self._open[order_id]
        return order.remaining_quantity

    @property
    def best_bid(self) -> int | None:
        return max(self._bids) if self._bids else None

    @property
    def best_ask(self) -> int | None:
        return min(self._asks) if self._asks else None

    @property
    def midpoint(self) -> Fraction | None:
        """Exact midpoint in ticks, including half ticks; None if one-sided."""
        bid, ask = self.best_bid, self.best_ask
        return None if bid is None or ask is None else Fraction(bid + ask, 2)

    @property
    def last_trade_price(self) -> int | None:
        return self._trades[-1].price_ticks if self._trades else None

    @property
    def trades(self) -> tuple[Trade, ...]:
        return tuple(self._trades)

    def depth(self, levels: int | None = None) -> dict[str, list[tuple[int, int]]]:
        """Aggregated (price_ticks, quantity), best price first on each side."""
        if levels is not None:
            self._positive_integer(levels, "levels")
        return {
            "bids": [
                (price, sum(order.remaining_quantity for order in self._bids[price]))
                for price in sorted(self._bids, reverse=True)[:levels]
            ],
            "asks": [
                (price, sum(order.remaining_quantity for order in self._asks[price]))
                for price in sorted(self._asks)[:levels]
            ],
        }

    def open_orders(self) -> tuple[RestingOrder, ...]:
        """Open order snapshots in original submission order."""
        return tuple(
            RestingOrder(
                order.order_id,
                order.side,
                order.price_ticks,
                order.remaining_quantity,
                order.sequence,
            )
            for order in sorted(self._open.values(), key=lambda order: order.sequence)
        )

    @staticmethod
    def _positive_integer(value: object, field: str) -> int:
        if isinstance(value, bool) or not isinstance(value, Integral) or value <= 0:
            raise ValueError(f"{field} must be a positive integer")
        return int(value)

    def _validate(self, request: OrderRequest) -> tuple[Side, OrderType, int, int | None]:
        if not isinstance(request, OrderRequest):
            raise TypeError("submit requires an OrderRequest")
        if (
            not isinstance(request.order_id, str)
            or not request.order_id
            or request.order_id != request.order_id.strip()
        ):
            raise ValueError("order_id must be a nonempty string without outer whitespace")
        if request.order_id in self._seen:
            raise ValueError(f"order_id already used: {request.order_id}")
        try:
            side = Side(request.side)
            order_type = OrderType(request.order_type)
        except (TypeError, ValueError) as exc:
            raise ValueError("invalid side or order_type") from exc
        quantity = self._positive_integer(request.quantity, "quantity")
        if order_type is OrderType.LIMIT:
            price = self._positive_integer(request.price_ticks, "price_ticks")
        else:
            if request.price_ticks is not None:
                raise ValueError("market orders must not specify price_ticks")
            price = None
        return side, order_type, quantity, price

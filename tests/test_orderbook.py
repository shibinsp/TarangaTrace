from dataclasses import FrozenInstanceError
from fractions import Fraction

import pytest

from tarangatrace.orderbook import MatchingEngine, OrderRequest, OrderType, Side


def limit(order_id, side, quantity, price):
    return OrderRequest(order_id, side, quantity, OrderType.LIMIT, price)


def market(order_id, side, quantity):
    return OrderRequest(order_id, side, quantity, OrderType.MARKET)


def state(engine):
    return engine.depth(), engine.open_orders(), engine.trades, engine.midpoint


def test_best_price_precedes_time_and_fifo_breaks_price_ties():
    engine = MatchingEngine()
    engine.submit(limit("expensive-first", "SELL", 8, 103))
    engine.submit(limit("best-first", "SELL", 3, 101))
    engine.submit(limit("best-second", "SELL", 5, 101))
    engine.submit(limit("middle-last", "SELL", 2, 102))

    result = engine.submit(market("take", "BUY", 11))

    assert [(t.maker_order_id, t.price_ticks, t.quantity) for t in result.trades] == [
        ("best-first", 101, 3),
        ("best-second", 101, 5),
        ("middle-last", 102, 2),
        ("expensive-first", 103, 1),
    ]
    assert (result.filled_quantity, result.remaining_quantity, result.cancelled_quantity) == (11, 0, 0)
    assert engine.depth() == {"bids": [], "asks": [(103, 7)]}
    assert engine.last_trade_price == 103


def test_sell_matches_highest_bid_and_uses_maker_price():
    engine = MatchingEngine()
    engine.submit(limit("low", "BUY", 8, 99))
    engine.submit(limit("high", "BUY", 5, 101))
    result = engine.submit(limit("sell", "SELL", 9, 100))
    assert [(t.price_ticks, t.quantity, t.taker_side) for t in result.trades] == [(101, 5, Side.SELL)]
    assert result.remaining_quantity == 4
    assert engine.depth() == {"bids": [(99, 8)], "asks": [(100, 4)]}
    assert engine.midpoint == Fraction(199, 2)


def test_partial_fill_keeps_maker_fifo_priority():
    engine = MatchingEngine()
    engine.submit(limit("a", "SELL", 5, 100))
    engine.submit(limit("b", "SELL", 5, 100))
    engine.submit(market("small", "BUY", 2))
    result = engine.submit(market("next", "BUY", 4))
    assert [(t.maker_order_id, t.quantity) for t in result.trades] == [("a", 3), ("b", 1)]
    assert engine.open_orders()[0].remaining_quantity == 4


def test_unfilled_market_remainder_is_cancelled_and_never_rests():
    engine = MatchingEngine()
    empty_result = engine.submit(market("empty", "BUY", 3))
    assert (empty_result.filled_quantity, empty_result.cancelled_quantity) == (0, 3)
    assert engine.open_orders() == ()
    assert engine.last_trade_price is None
    engine.submit(limit("maker", "BUY", 2, 50))
    result = engine.submit(market("too-large", "SELL", 10))
    assert (result.filled_quantity, result.remaining_quantity, result.cancelled_quantity) == (2, 0, 8)
    assert engine.depth() == {"bids": [], "asks": []}
    assert engine.midpoint is None


def test_cancel_middle_order_preserves_fifo_and_removes_empty_levels():
    engine = MatchingEngine()
    for name in ("a", "b", "c"):
        engine.submit(limit(name, "BUY", 3, 100))
    assert engine.cancel("b") == 3
    result = engine.submit(market("sell", "SELL", 4))
    assert [(t.maker_order_id, t.quantity) for t in result.trades] == [("a", 3), ("c", 1)]
    assert engine.cancel("c") == 2
    assert engine.best_bid is None
    before = state(engine)
    with pytest.raises(KeyError):
        engine.cancel("c")
    assert state(engine) == before


@pytest.mark.parametrize("invalid_request", [
    limit("", "BUY", 1, 101),
    limit(" space ", "BUY", 1, 101),
    limit(123, "BUY", 1, 101),
    limit("bad", "HOLD", 1, 101),
    limit("bad", "BUY", 0, 101),
    limit("bad", "BUY", -1, 101),
    limit("bad", "BUY", 1.5, 101),
    limit("bad", "BUY", True, 101),
    limit("bad", "BUY", 1, None),
    limit("bad", "BUY", 1, 0),
    limit("bad", "BUY", 1, 101.0),
    limit("bad", "BUY", 1, False),
    OrderRequest("bad", "BUY", 1, "IOC", 101),
    OrderRequest("bad", "BUY", 1, "MARKET", 101),
])
def test_invalid_submission_is_atomic(invalid_request):
    engine = MatchingEngine()
    engine.submit(limit("maker", "SELL", 5, 100))
    before = state(engine)
    with pytest.raises(ValueError):
        engine.submit(invalid_request)
    assert state(engine) == before
    # The invalid submission does not consume a sequence number or its ID.
    engine.submit(limit("bad", "BUY", 2, 99))
    assert engine.open_orders()[-1].sequence == 2


@pytest.mark.parametrize("terminal_action", ["filled", "cancelled", "open", "empty_market"])
def test_accepted_ids_are_never_reused(terminal_action):
    engine = MatchingEngine()
    if terminal_action == "empty_market":
        engine.submit(market("id", "BUY", 2))
    else:
        engine.submit(limit("id", "BUY", 2, 100))
    if terminal_action == "filled":
        engine.submit(market("other", "SELL", 2))
    elif terminal_action == "cancelled":
        engine.cancel("id")
    before = state(engine)
    with pytest.raises(ValueError, match="already used"):
        engine.submit(limit("id", "SELL", 3, 99))
    assert state(engine) == before


def test_aggregated_depth_and_detached_snapshots():
    engine = MatchingEngine()
    engine.submit(limit("a", "BUY", 2, 99))
    engine.submit(limit("b", "BUY", 3, 99))
    engine.submit(limit("c", "BUY", 4, 98))
    engine.submit(limit("d", "SELL", 7, 102))
    assert engine.best_bid == 99
    assert engine.best_ask == 102
    assert engine.midpoint == Fraction(201, 2)
    assert engine.depth(1) == {"bids": [(99, 5)], "asks": [(102, 7)]}
    snapshot = engine.depth()
    snapshot["bids"].clear()
    assert engine.depth()["bids"] == [(99, 5), (98, 4)]
    with pytest.raises(FrozenInstanceError):
        engine.open_orders()[0].remaining_quantity = 0
    for invalid in (0, -1, True, 1.0):
        with pytest.raises(ValueError):
            engine.depth(invalid)


def test_quantity_conservation_across_deterministic_order_stream():
    import random

    generator = random.Random(71)
    engine = MatchingEngine()
    submitted, cancelled = 0, 0
    for index in range(250):
        side = generator.choice(["BUY", "SELL"])
        quantity = generator.randint(1, 30)
        request = (
            market(str(index), side, quantity)
            if generator.random() < 0.25
            else limit(str(index), side, quantity, generator.randint(95, 105))
        )
        result = engine.submit(request)
        assert result.requested_quantity == result.filled_quantity + result.remaining_quantity + result.cancelled_quantity
        submitted += quantity
        cancelled += result.cancelled_quantity
        if engine.open_orders() and generator.random() < 0.15:
            cancelled += engine.cancel(generator.choice(engine.open_orders()).order_id)
        resting = sum(order.remaining_quantity for order in engine.open_orders())
        assert submitted == 2 * sum(trade.quantity for trade in engine.trades) + cancelled + resting
        if engine.best_bid is not None and engine.best_ask is not None:
            assert engine.best_bid < engine.best_ask

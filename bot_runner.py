# bot_runner.py
import os, re, asyncio, logging, time, random
from typing import List, Tuple, Optional

# Load .env so ACCOUNT_INDEX, API_KEY_INDEX, ZK_BASE_URL, etc. are visible
from dotenv import load_dotenv, find_dotenv
load_dotenv(find_dotenv(), override=False)

from lighter_client import LighterBot, load_config, MarketSpec


def _setup_logging() -> None:
    level_name = os.getenv("LOG_LEVEL", "INFO").upper()
    level = getattr(logging, level_name, logging.INFO)
    # Keep the format short so logs are readable
    logging.basicConfig(level=level, format="%(levelname)s:%(message)s")


def _safe_err(e: BaseException) -> str:
    try:
        return str(e)
    except Exception:
        return "<unprintable exception>"


class RR:
    def __init__(self) -> None:
        self.i = 0

    def next(self, n: int, k: int) -> List[int]:
        if n <= 0 or k <= 0:
            return []
        out = []
        for _ in range(min(k, n)):
            out.append(self.i % n)
            self.i = (self.i + 1) % n
        return out


_rr = RR()


async def _build_market_table(bot: LighterBot, ids: List[str]) -> List[Tuple[int, str, MarketSpec]]:
    table: List[Tuple[int, str, MarketSpec]] = []
    for mid in ids:
        try:
            mkt_idx = await bot.resolve_market_index(None, mid)
            spec = await bot.get_market_spec(market_index=mkt_idx, market_id=None)
            table.append((mkt_idx, mid, spec))
        except Exception as e:
            logging.debug(f"skip mid={mid}: {_safe_err(e)}")
            continue
    return table


async def _last_close(bot: LighterBot, mid: str, res: str) -> Optional[float]:
    try:
        rows = (await bot.get_candles(market_index=None, market_id=mid, resolution=res, limit=1))["candlesticks"]
        if not rows:
            return None
        return float(rows[-1]["close"])
    except Exception as e:
        logging.debug(f"no last close for market_id={mid}: {_safe_err(e)}")
        return None


def _quantize(v: float, step: float) -> float:
    if step <= 0:
        return v
    import math
    return max(step, math.floor(v / step) * step)


async def _firehose_candidates(
    bot: LighterBot,
    market_table: List[Tuple[int, str, MarketSpec]],
    *,
    per_scan: int,
    notional_quote: float,
    res: str,
) -> List[Tuple[int, bool, int, int, str, float]]:
    """
    Return list of tuples:
      (market_index, is_ask, base_amount_int, price_int, reason, strength)
    """
    n = len(market_table)
    idxs = _rr.next(n, per_scan)
    out: List[Tuple[int, bool, int, int, str, float]] = []

    for j, row_i in enumerate(idxs):
        mkt_idx, mid, spec = market_table[row_i]
        px = await _last_close(bot, mid, res)
        if px is None or px <= 0:
            continue

        # quantize price & size before converting to ints
        q_px = _quantize(px, spec.tick_size)
        price_int = max(1, int(round(q_px * spec.price_scale)))

        base_units = max(notional_quote / q_px, spec.lot_size)
        q_base = _quantize(base_units, spec.lot_size)
        base_amount_int = max(1, int(round(q_base * spec.base_scale)))

        # alternate sides to exercise both paths
        is_ask = bool((j % 2) == 0)
        out.append((mkt_idx, is_ask, base_amount_int, price_int, "firehose", 1.00))
    return out


async def main_loop():
    cfg = load_config()
    bot = LighterBot(cfg)
    await bot.start()
    logging.info("scan: initializing")

    try:
        ov = await bot.get_markets_overview()
        ids = sorted({*LighterBot._ids_from(ov)})
        market_ids = sorted(ids, key=lambda s: int(re.sub(r"\D", "", s)) if re.search(r"\d", s) else 10**9)
        logging.info(f"scan: kept={len(market_ids)} with_index=0 id_only={len(market_ids)}")

        market_table = await _build_market_table(bot, market_ids)

        per_scan = int(os.getenv("LIVE_MAX_ORDERS_PER_SCAN", "8"))
        res = os.getenv("SCAN_RES", "1m")
        notional = float(os.getenv("LIVE_MAX_NOTIONAL_USD", "25"))
        scan_sleep = int(os.getenv("SCAN_INTERVAL_SEC", "5"))

        pass_no = 0
        while True:
            pass_no += 1
            t0 = time.time()

            cands = await _firehose_candidates(
                bot,
                market_table,
                per_scan=per_scan,
                notional_quote=notional,
                res=res,
            )

            sent = rej = 0
            for (mkt_idx, is_ask, base_amt, price_int, reason, strength) in cands:
                coi = random.randrange(10**9, 2 * 10**9)
                try:
                    await bot.create_order(
                        market_index=int(mkt_idx),
                        client_order_index=int(coi),
                        base_amount_int=int(base_amt),
                        price_int=int(price_int),
                        is_ask=bool(is_ask),
                        reduce_only=0,
                        trigger_price_int=0,
                        expire_at_ms=0,
                    )
                    sent += 1
                except Exception as e:
                    rej += 1
                    logging.info(
                        f"REJECT idx={mkt_idx} side={'SELL' if is_ask else 'BUY'} "
                        f"notional≈{notional:.2f} reason={reason} str={strength:.2f} "
                        f"err={_safe_err(e)}"
                    )

            dt = time.time() - t0
            logging.info(
                f"PASS {pass_no}: ids={len(market_table)} candidates={len(cands)} "
                f"sent={sent} rej={rej} dt={dt:.2f}s"
            )
            await asyncio.sleep(scan_sleep)
    finally:
        await bot.stop()


if __name__ == "__main__":
    _setup_logging()
    asyncio.run(main_loop())

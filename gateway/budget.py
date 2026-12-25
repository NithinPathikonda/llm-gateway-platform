"""Monthly IST team budgets and daily IST platform paid-provider cap.

Uses atomic Redis Lua scripts (budget_reserve.lua and budget_settle.lua) with:
- 5-minute reservation TTL so a crashed gateway cannot lock budget forever
- Missing-key rebuild from Postgres ``traces`` via SET NX
- Bounded in-memory backup ledger when Redis or Postgres rebuild is unavailable
- Shared reserve/settle mechanism for PLATFORM_DAILY_CAP_INR on PAID_PROVIDERS
"""

from __future__ import annotations

import asyncio
import logging
import time
import uuid
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from gateway.usage import MICRO_INR_PER_INR, format_micro_inr
from shared.db import db_connection
from shared.schemas import APIError

logger = logging.getLogger(__name__)

LUA_DIR = Path(__file__).resolve().parents[1] / "shared" / "lua"
RESERVE_SCRIPT_SRC = (LUA_DIR / "budget_reserve.lua").read_text(encoding="utf-8")
SETTLE_SCRIPT_SRC = (LUA_DIR / "budget_settle.lua").read_text(encoding="utf-8")

IST = ZoneInfo("Asia/Kolkata")
RESERVATION_TTL_MS = 5 * 60 * 1000  # 5 minutes
REDIS_OP_TIMEOUT_S = 0.25
DB_REBUILD_TIMEOUT_S = 2.0
SETTLE_ATTEMPTS = 3
SETTLE_TIMEOUT_S = 2.0
SETTLE_RETRY_DELAY_S = 0.5
MAX_BACKUP_LEDGERS = 2048
MAX_RESERVATIONS_PER_LEDGER = 4096


def ist_month_info(now_ms: int) -> tuple[str, str, int, datetime, datetime]:
    """Return (yyyymm, reset_date_str, ttl_s, month_start_utc, month_end_utc) for IST."""
    dt_ist = datetime.fromtimestamp(now_ms / 1000.0, tz=IST)
    yyyymm = f"{dt_ist.year:04d}{dt_ist.month:02d}"
    month_start_ist = datetime(dt_ist.year, dt_ist.month, 1, 0, 0, 0, tzinfo=IST)
    if dt_ist.month == 12:
        next_month_ist = datetime(dt_ist.year + 1, 1, 1, 0, 0, 0, tzinfo=IST)
    else:
        next_month_ist = datetime(dt_ist.year, dt_ist.month + 1, 1, 0, 0, 0, tzinfo=IST)

    reset_date_str = next_month_ist.strftime("%Y-%m-%d 00:00 IST")
    # Expire keys 5 days after the IST month ends.
    expire_at_ist = next_month_ist + timedelta(days=5)
    ttl_s = max(60, int((expire_at_ist - dt_ist).total_seconds()))
    return (
        yyyymm,
        reset_date_str,
        ttl_s,
        month_start_ist.astimezone(timezone.utc),
        next_month_ist.astimezone(timezone.utc),
    )


def ist_day_info(now_ms: int) -> tuple[str, int]:
    """Return (yyyymmdd, ttl_s) for IST daily platform cap."""
    dt_ist = datetime.fromtimestamp(now_ms / 1000.0, tz=IST)
    yyyymmdd = f"{dt_ist.year:04d}{dt_ist.month:02d}{dt_ist.day:02d}"
    next_day_ist = datetime(dt_ist.year, dt_ist.month, dt_ist.day, 0, 0, 0, tzinfo=IST) + timedelta(
        days=1
    )
    expire_at_ist = next_day_ist + timedelta(days=3)
    ttl_s = max(60, int((expire_at_ist - dt_ist).total_seconds()))
    return yyyymmdd, ttl_s


@dataclass
class Reservation:
    """Handle for an open budget reservation (team monthly or platform daily)."""

    reservation_id: str
    scope: str  # "team" or "platform"
    team_id: int | None
    period_key: str  # yyyymm for team, yyyymmdd for platform
    key_ttl_s: int
    used_redis: bool
    settled: bool = False


@dataclass
class _LocalLedger:
    """In-memory fallback ledger for one ``(team_id, yyyymm)`` period when Redis is down.

    ``settled_inr`` is in integer micro-rupees; ``reservations`` maps ``reservation_id``
    to ``(expiry_ms, reserve_inr, reserve_tok)``.
    """

    settled_inr: int = 0
    settled_tok: int = 0
    # reservation_id -> (expiry_ms, reserve_inr, reserve_tok)
    reservations: dict[str, tuple[int, int, int]] = field(default_factory=dict)


class BudgetManager:
    """Manages atomic budget reservations, settlements, trace rebuilds, and daily caps.

    Created once per gateway process in ``gateway/app.py`` and used by ``gateway/pipeline.py``
    before every provider call and in ``finally`` to settle actual usage.
    """

    def __init__(
        self,
        redis_client: Any,
        *,
        db_pool: Any = None,
        clock_ms: Callable[[], int] | None = None,
        platform_daily_cap_inr: int = 60,
        max_backup_ledgers: int = MAX_BACKUP_LEDGERS,
    ) -> None:
        """Register Lua budget scripts and configure the daily paid-provider cap (in INR)."""
        self._redis = redis_client
        self._db_pool = db_pool
        self._clock_ms = clock_ms
        self._platform_daily_cap_micro_inr = max(0, int(platform_daily_cap_inr)) * MICRO_INR_PER_INR
        self._max_backup_ledgers = max_backup_ledgers

        has_lua = redis_client is not None and hasattr(redis_client, "register_script")
        self._reserve_script = (
            redis_client.register_script(RESERVE_SCRIPT_SRC) if has_lua else None
        )
        self._settle_script = (
            redis_client.register_script(SETTLE_SCRIPT_SRC) if has_lua else None
        )
        # Bounded LRU map: (team_id, yyyymm) -> _LocalLedger
        self._local_ledgers: OrderedDict[tuple[int, str], _LocalLedger] = OrderedDict()

    def set_db_pool(self, db_pool: Any) -> None:
        """Use a Postgres pool that became available after startup."""
        self._db_pool = db_pool

    def _now_ms(self) -> int:
        """Return current epoch milliseconds using the test clock override when set."""
        if self._clock_ms is not None:
            return int(self._clock_ms())
        return int(time.time() * 1000)

    def _now_arg(self) -> str:
        """Return the test clock override in epoch ms, or empty string to use Redis TIME."""
        return str(int(self._clock_ms())) if self._clock_ms is not None else ""

    @staticmethod
    def _team_keys(team_id: int, yyyymm: str) -> tuple[str, str, str]:
        """Return Redis ``(inr_key, tok_key, reservations_key)`` for a team's IST month."""
        base = f"bud:{team_id}:{yyyymm}"
        return f"{base}:inr", f"{base}:tok", f"{base}:res"

    @staticmethod
    def _platform_keys(yyyymmdd: str) -> tuple[str, str, str]:
        """Return Redis ``(inr_key, tok_key, reservations_key)`` for the IST daily paid cap."""
        base = f"bud:platform:{yyyymmdd}"
        return f"{base}:inr", f"{base}:tok", f"{base}:res"

    def _get_or_create_ledger(self, team_id: int, yyyymm: str) -> _LocalLedger:
        """Return the bounded LRU backup ledger for ``(team_id, yyyymm)``, evicting oldest if full."""
        key = (team_id, yyyymm)
        ledger = self._local_ledgers.get(key)
        if ledger is None:
            if len(self._local_ledgers) >= self._max_backup_ledgers:
                self._local_ledgers.popitem(last=False)
            ledger = _LocalLedger()
            self._local_ledgers[key] = ledger
        else:
            self._local_ledgers.move_to_end(key)
        return ledger

    def _sync_local_settled(self, team_id: int, yyyymm: str, settled_inr: int, settled_tok: int) -> None:
        """Mirror Redis settled spend into the local backup ledger so failover starts warm."""
        ledger = self._get_or_create_ledger(team_id, yyyymm)
        ledger.settled_inr = settled_inr
        ledger.settled_tok = settled_tok

    @staticmethod
    def _raise_if_at_limit(
        *,
        used_inr: int,
        used_tok: int,
        budget_micro_inr: int,
        token_budget: int | None,
        reset_date: str,
    ) -> None:
        """Raise 429 when a team has already reached or exceeded its rupee or token limit."""
        if used_inr >= budget_micro_inr:
            raise APIError(
                429,
                "budget_exceeded",
                f"Monthly rupee budget exceeded: limit {format_micro_inr(budget_micro_inr)}, "
                f"used {format_micro_inr(used_inr)}. Resets {reset_date}.",
            )
        if token_budget is not None and used_tok >= token_budget:
            raise APIError(
                429,
                "token_budget_exceeded",
                f"Monthly token budget exceeded: limit {token_budget} tokens, "
                f"used {used_tok} tokens. Resets {reset_date}.",
            )

    def _check_local(
        self,
        *,
        team_id: int,
        yyyymm: str,
        reset_date: str,
        budget_micro_inr: int,
        token_budget: int | None,
    ) -> None:
        """Read-only budget check against the in-memory backup ledger. Reserves nothing."""
        now_ms = self._now_ms()
        ledger = self._local_ledgers.get((team_id, yyyymm))
        settled_inr = ledger.settled_inr if ledger is not None else 0
        settled_tok = ledger.settled_tok if ledger is not None else 0
        open_inr = (
            sum(inr for exp, inr, _ in ledger.reservations.values() if exp > now_ms)
            if ledger is not None
            else 0
        )
        open_tok = (
            sum(tok for exp, _, tok in ledger.reservations.values() if exp > now_ms)
            if ledger is not None
            else 0
        )
        self._raise_if_at_limit(
            used_inr=settled_inr + open_inr,
            used_tok=settled_tok + open_tok,
            budget_micro_inr=budget_micro_inr,
            token_budget=token_budget,
            reset_date=reset_date,
        )

    async def check_team_budget(
        self,
        *,
        team_id: int,
        budget_micro_inr: int,
        token_budget: int | None,
        redis_state: dict[str, bool] | None = None,
    ) -> None:
        """Read-only pre-check before cache lookup; raises 429 if already at limit.

        Never creates or modifies any reservation so cached hits cost nothing and leave
        no open reservation in Redis or the local backup ledger.
        """
        now_ms = self._now_ms()
        yyyymm, reset_date, key_ttl_s, start_utc, end_utc = ist_month_info(now_ms)
        redis_ok = redis_state.get("ok", True) if redis_state is not None else True

        if self._reserve_script is not None and redis_ok:
            inr_key, tok_key, res_key = self._team_keys(team_id, yyyymm)
            for attempt in range(2):
                try:
                    async with asyncio.timeout(REDIS_OP_TIMEOUT_S):
                        raw_inr, raw_tok = await self._redis.mget([inr_key, tok_key])
                        raw_res = await self._redis.hgetall(res_key)
                except Exception as exc:  # noqa: BLE001 - fall back to local backup ledger
                    if redis_state is not None:
                        redis_state["ok"] = False
                    logger.warning(
                        "Budget pre-check Redis failed (%s); using local backup",
                        type(exc).__name__,
                    )
                    break

                if raw_inr is None:
                    if attempt == 0:
                        rebuilt = await self._rebuild_month_from_traces(
                            team_id=team_id,
                            yyyymm=yyyymm,
                            key_ttl_s=key_ttl_s,
                            start_utc=start_utc,
                            end_utc=end_utc,
                        )
                        if rebuilt:
                            continue
                    break

                settled_inr = int(raw_inr or 0)
                settled_tok = int(raw_tok or 0)
                open_inr = 0
                open_tok = 0
                if isinstance(raw_res, dict):
                    for raw_val in raw_res.values():
                        val = raw_val.decode() if isinstance(raw_val, bytes) else str(raw_val)
                        parts = val.split(":")
                        if len(parts) != 3:
                            continue
                        try:
                            exp_ms, r_inr, r_tok = int(parts[0]), int(parts[1]), int(parts[2])
                        except ValueError:
                            continue
                        if exp_ms > now_ms:
                            open_inr += r_inr
                            open_tok += r_tok

                self._sync_local_settled(team_id, yyyymm, settled_inr, settled_tok)
                self._raise_if_at_limit(
                    used_inr=settled_inr + open_inr,
                    used_tok=settled_tok + open_tok,
                    budget_micro_inr=budget_micro_inr,
                    token_budget=token_budget,
                    reset_date=reset_date,
                )
                return

        self._check_local(
            team_id=team_id,
            yyyymm=yyyymm,
            reset_date=reset_date,
            budget_micro_inr=budget_micro_inr,
            token_budget=token_budget,
        )

    def _reserve_local(
        self,
        *,
        team_id: int,
        yyyymm: str,
        reset_date: str,
        key_ttl_s: int,
        reserve_inr: int,
        reserve_tok: int,
        budget_micro_inr: int,
        token_budget: int | None,
    ) -> Reservation:
        """Reserve budget against the in-memory backup ledger or raise 429 budget_exceeded."""
        now_ms = self._now_ms()
        ledger = self._get_or_create_ledger(team_id, yyyymm)

        # Prune expired reservations
        expired = [rid for rid, (exp, _, _) in ledger.reservations.items() if exp <= now_ms]
        for rid in expired:
            ledger.reservations.pop(rid, None)

        open_inr = sum(inr for _, inr, _ in ledger.reservations.values())
        open_tok = sum(tok for _, _, tok in ledger.reservations.values())
        used_inr = ledger.settled_inr + open_inr
        used_tok = ledger.settled_tok + open_tok

        if used_inr + reserve_inr > budget_micro_inr:
            raise APIError(
                429,
                "budget_exceeded",
                f"Monthly rupee budget exceeded: limit {format_micro_inr(budget_micro_inr)}, "
                f"used {format_micro_inr(used_inr)}, this request needs "
                f"{format_micro_inr(reserve_inr)}. Resets {reset_date}.",
            )
        if token_budget is not None and used_tok + reserve_tok > token_budget:
            raise APIError(
                429,
                "token_budget_exceeded",
                f"Monthly token budget exceeded: limit {token_budget} tokens, "
                f"used {used_tok} tokens, this request needs {reserve_tok} tokens. "
                f"Resets {reset_date}.",
            )

        res_id = uuid.uuid4().hex
        if len(ledger.reservations) >= MAX_RESERVATIONS_PER_LEDGER:
            # Drop oldest reservation entry to keep memory strictly bounded.
            oldest_key = next(iter(ledger.reservations))
            ledger.reservations.pop(oldest_key, None)
        ledger.reservations[res_id] = (now_ms + RESERVATION_TTL_MS, reserve_inr, reserve_tok)
        return Reservation(
            reservation_id=res_id,
            scope="team",
            team_id=team_id,
            period_key=yyyymm,
            key_ttl_s=key_ttl_s,
            used_redis=False,
        )

    async def _rebuild_month_from_traces(
        self,
        *,
        team_id: int,
        yyyymm: str,
        key_ttl_s: int,
        start_utc: datetime,
        end_utc: datetime,
    ) -> bool:
        """Rebuild missing bud:{team}:{yyyymm}:{inr,tok} from Postgres traces with SET NX.

        Returns True if keys were initialized in Redis, False if Postgres or Redis failed.
        """
        if self._db_pool is None:
            # Saving zero here would wipe the team's real spend for the month.
            return False

        total_inr = 0
        total_tok = 0
        try:
            async with db_connection(self._db_pool, DB_REBUILD_TIMEOUT_S) as conn:
                row = await conn.fetchrow(
                    """
                    SELECT
                        COALESCE(SUM(cost_micro_inr), 0) AS total_inr,
                        COALESCE(SUM(input_tokens + output_tokens), 0) AS total_tok
                    FROM traces
                    WHERE team_id = $1 AND ts >= $2 AND ts < $3
                    """,
                    team_id,
                    start_utc,
                    end_utc,
                )
            if row is not None and "total_inr" in row and "total_tok" in row:
                total_inr = int(row["total_inr"] or 0)
                total_tok = int(row["total_tok"] or 0)
        except Exception as exc:  # noqa: BLE001 - fall back to local ledger if Postgres fails
            logger.warning(
                "Budget rebuild from traces failed (%s); falling back to local ledger",
                type(exc).__name__,
            )
            return False

        inr_key, tok_key, _res_key = self._team_keys(team_id, yyyymm)
        try:
            async with asyncio.timeout(REDIS_OP_TIMEOUT_S):
                await self._redis.set(inr_key, str(total_inr), nx=True, ex=key_ttl_s)
                await self._redis.set(tok_key, str(total_tok), nx=True, ex=key_ttl_s)
            self._sync_local_settled(team_id, yyyymm, total_inr, total_tok)
            return True
        except Exception as exc:  # noqa: BLE001
            logger.warning("Budget SET NX rebuild failed (Redis %s)", type(exc).__name__)
            return False

    async def reserve_team_budget(
        self,
        *,
        team_id: int,
        budget_micro_inr: int,
        token_budget: int | None,
        reserve_inr: int,
        reserve_tok: int,
        redis_state: dict[str, bool] | None = None,
    ) -> Reservation:
        """Atomically reserve rupee and token budget for a team before calling any provider."""
        now_ms = self._now_ms()
        yyyymm, reset_date, key_ttl_s, start_utc, end_utc = ist_month_info(now_ms)
        redis_ok = redis_state.get("ok", True) if redis_state is not None else True

        if self._reserve_script is not None and redis_ok:
            inr_key, tok_key, res_key = self._team_keys(team_id, yyyymm)
            res_id = uuid.uuid4().hex
            tok_limit_arg = str(token_budget) if token_budget is not None else "-1"

            for attempt in range(2):
                try:
                    async with asyncio.timeout(REDIS_OP_TIMEOUT_S):
                        result = await self._reserve_script(
                            keys=[inr_key, tok_key, res_key],
                            args=[
                                self._now_arg(),
                                res_id,
                                str(reserve_inr),
                                str(reserve_tok),
                                str(budget_micro_inr),
                                tok_limit_arg,
                                str(RESERVATION_TTL_MS),
                                str(key_ttl_s),
                                "1",
                            ],
                        )
                except Exception as exc:  # noqa: BLE001 - fall back to local backup ledger
                    if redis_state is not None:
                        redis_state["ok"] = False
                    logger.warning(
                        "Budget reserve Redis failed (%s); using local backup",
                        type(exc).__name__,
                    )
                    break

                code = int(result[0])
                if code == -1 and attempt == 0:
                    rebuilt = await self._rebuild_month_from_traces(
                        team_id=team_id,
                        yyyymm=yyyymm,
                        key_ttl_s=key_ttl_s,
                        start_utc=start_utc,
                        end_utc=end_utc,
                    )
                    if rebuilt:
                        continue
                    # Rebuild failed (DB or Redis error) -> fall back to local ledger.
                    break

                reason_code = int(result[1])
                used_inr = int(result[2])
                used_tok = int(result[3])
                settled_inr = int(result[4])
                settled_tok = int(result[5])
                self._sync_local_settled(team_id, yyyymm, settled_inr, settled_tok)

                if code == 1:
                    return Reservation(
                        reservation_id=res_id,
                        scope="team",
                        team_id=team_id,
                        period_key=yyyymm,
                        key_ttl_s=key_ttl_s,
                        used_redis=True,
                    )
                if reason_code == 1:
                    raise APIError(
                        429,
                        "budget_exceeded",
                        f"Monthly rupee budget exceeded: limit {format_micro_inr(budget_micro_inr)}, "
                        f"used {format_micro_inr(used_inr)}, this request needs "
                        f"{format_micro_inr(reserve_inr)}. Resets {reset_date}.",
                    )
                raise APIError(
                    429,
                    "token_budget_exceeded",
                    f"Monthly token budget exceeded: limit {token_budget} tokens, "
                    f"used {used_tok} tokens, this request needs {reserve_tok} tokens. "
                    f"Resets {reset_date}.",
                )

        return self._reserve_local(
            team_id=team_id,
            yyyymm=yyyymm,
            reset_date=reset_date,
            key_ttl_s=key_ttl_s,
            reserve_inr=reserve_inr,
            reserve_tok=reserve_tok,
            budget_micro_inr=budget_micro_inr,
            token_budget=token_budget,
        )

    async def settle(
        self,
        reservation: Reservation | None,
        *,
        actual_inr: int,
        actual_tok: int,
    ) -> None:
        """Settle a reservation exactly once (removes reservation and adds real spend).

        If the reservation was created in Redis, it is settled there even if another Redis
        call failed later during the request, with retries for a short outage.
        """
        if reservation is None or reservation.settled:
            return
        reservation.settled = True

        actual_inr = max(0, int(actual_inr))
        actual_tok = max(0, int(actual_tok))

        if reservation.used_redis and self._settle_script is not None:
            if reservation.scope == "team" and reservation.team_id is not None:
                keys = list(self._team_keys(reservation.team_id, reservation.period_key))
            else:
                keys = list(self._platform_keys(reservation.period_key))
            args = [
                reservation.reservation_id,
                str(actual_inr),
                str(actual_tok),
                str(reservation.key_ttl_s),
            ]
            # This runs in the background, so it can wait longer than a request would.
            # Retrying is safe: the script charges only while the reservation exists.
            for attempt in range(SETTLE_ATTEMPTS):
                try:
                    async with asyncio.timeout(SETTLE_TIMEOUT_S):
                        res = await self._settle_script(keys=keys, args=args)
                    break
                except Exception as exc:  # noqa: BLE001 - the reservation expires by itself
                    logger.warning(
                        "Budget settle attempt %d of %d failed (Redis %s)",
                        attempt + 1,
                        SETTLE_ATTEMPTS,
                        type(exc).__name__,
                    )
                    if attempt + 1 < SETTLE_ATTEMPTS:
                        await asyncio.sleep(SETTLE_RETRY_DELAY_S * (attempt + 1))
            else:
                return

            if reservation.scope == "team" and reservation.team_id is not None:
                self._sync_local_settled(
                    reservation.team_id,
                    reservation.period_key,
                    int(res[1]),
                    int(res[2]),
                )
            return

        # Local backup ledger settlement
        if reservation.scope == "team" and reservation.team_id is not None:
            ledger = self._local_ledgers.get((reservation.team_id, reservation.period_key))
            if ledger is not None:
                removed = ledger.reservations.pop(reservation.reservation_id, None)
                if removed is not None:
                    ledger.settled_inr += actual_inr
                    ledger.settled_tok += actual_tok

    async def reserve_platform_cap(
        self,
        *,
        reserve_inr: int,
        redis_state: dict[str, bool] | None = None,
    ) -> Reservation | None:
        """Reserve against PLATFORM_DAILY_CAP_INR for a paid provider call.

        Returns a Reservation if allowed, or None if the cap is reached or Redis is unavailable.
        """
        redis_ok = redis_state.get("ok", True) if redis_state is not None else True
        if self._reserve_script is None or not redis_ok:
            return None

        now_ms = self._now_ms()
        yyyymmdd, key_ttl_s = ist_day_info(now_ms)
        inr_key, tok_key, res_key = self._platform_keys(yyyymmdd)
        res_id = uuid.uuid4().hex

        try:
            async with asyncio.timeout(REDIS_OP_TIMEOUT_S):
                result = await self._reserve_script(
                    keys=[inr_key, tok_key, res_key],
                    args=[
                        self._now_arg(),
                        res_id,
                        str(reserve_inr),
                        "0",
                        str(self._platform_daily_cap_micro_inr),
                        "-1",
                        str(RESERVATION_TTL_MS),
                        str(key_ttl_s),
                        "0",
                    ],
                )
        except Exception as exc:  # noqa: BLE001
            if redis_state is not None:
                redis_state["ok"] = False
            logger.warning("Platform cap Redis failed (%s); skipping paid provider", type(exc).__name__)
            return None

        if int(result[0]) == 1:
            return Reservation(
                reservation_id=res_id,
                scope="platform",
                team_id=None,
                period_key=yyyymmdd,
                key_ttl_s=key_ttl_s,
                used_redis=True,
            )
        return None

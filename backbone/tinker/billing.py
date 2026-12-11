# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""What Tinker's billing API says this organization used since a UTC time.

    python -m backbone.tinker.billing 2026-11-17T00:00:00Z

One line per (session, run metadata, usage type): tokens and Tinker's
estimated USD, then totals. Needs TINKER_API_KEY with a billing role.
"""

from __future__ import annotations

import collections
import datetime as dt
import os
import sys


def main() -> None:
    site = os.environ.get("TINKER_SITE")
    if site and site not in sys.path:
        sys.path.append(site)
    import tinker

    start = dt.datetime.fromisoformat(sys.argv[1].replace("Z", "+00:00"))
    end = dt.datetime.now(dt.timezone.utc).replace(minute=0, second=0, microsecond=0) + dt.timedelta(hours=1)
    usage = tinker.AdminClient().get_billing_usage(start, end).result()
    rows = collections.defaultdict(lambda: [0, 0.0, 0])
    for e in usage.data:
        meta = (usage.sessions.get(e.session_id) or tinker.types.BillingUsageSession()).user_metadata or {}
        info = e.event_info
        kind = getattr(info, "type", "?") + ("_cached" if getattr(info, "cached", False) else "")
        key = (e.session_id, meta.get("run", "-"), e.base_model, kind)
        rows[key][0] += getattr(info, "token_count", 0) or 0
        rows[key][1] += e.estimated_cost_usd or 0.0
        rows[key][2] += e.estimated_cost_usd is None
    total = 0.0
    for (sid, run, model, kind), (tokens, usd, unpriced) in sorted(rows.items(), key=lambda kv: kv[0][1]):
        total += usd
        print(f"session={sid} run={run} model={model} type={kind} tokens={tokens} usd={usd:.4f} unpriced_buckets={unpriced}")
    print(f"total_usd={total:.4f} cost_data_through={usage.cost_data_through} window={start.isoformat()}..{end.isoformat()}")


if __name__ == "__main__":
    main()

"""僅在 P3 server 的環境變數啟用時安裝量測 hook。"""

import os

if os.environ.get("MAC_KV_P3_TRACE"):
    import p3_hooks

    p3_hooks.install(os.environ["MAC_KV_P3_TRACE"])

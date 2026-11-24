"""保存 vLLM 原生 KV events，區分 prefix hash 移除與 block lifetime 指標。"""

import json
import threading
import time

import msgspec
import zmq


def json_default(value):
    if isinstance(value, bytes):
        return {"bytes_hex": value.hex()}
    raise TypeError(f"不支援的事件值：{type(value)}")


def hash_keys(event):
    return [json.dumps([event.get("group_idx"), event.get("medium"), value],
                       sort_keys=True, default=json_default)
            for value in event.get("block_hashes", [])]


def summarize(events):
    stored = [key for event in events if event.get("type") == "BlockStored" for key in hash_keys(event)]
    removed = [key for event in events if event.get("type") == "BlockRemoved" for key in hash_keys(event)]
    return {"stored_hash_keys": stored, "removed_hash_keys": removed,
            "removed_hash_occurrences": len(removed), "unique_removed_hashes": len(set(removed)),
            "cache_clear_events": sum(event.get("type") == "AllBlocksCleared" for event in events)}


class EventCollector:
    def __init__(self, endpoint, out):
        self.endpoint = endpoint
        self.path = out / "kv_events.jsonl"
        self.events = []
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.ready = threading.Event()
        self.error = None
        self.last_received = 0
        self.thread = threading.Thread(target=self.collect, daemon=True)

    def collect(self):
        context = zmq.Context()
        socket = context.socket(zmq.SUB)
        socket.setsockopt(zmq.LINGER, 0)
        socket.setsockopt(zmq.SUBSCRIBE, b"p2")
        sequence = None
        try:
            socket.connect(self.endpoint)
            self.ready.set()
            with self.path.open("w") as raw:
                while not self.stop.is_set():
                    if not socket.poll(100):
                        continue
                    frames = socket.recv_multipart()
                    if len(frames) != 3:
                        raise ValueError("不符預期的 KV event frame 數")
                    current = int.from_bytes(frames[1], "big")
                    decoded = msgspec.msgpack.decode(frames[2])
                    record = {"sequence": current, "received_monotonic_s": time.perf_counter(),
                              "batch": decoded, "frames_hex": [frame.hex() for frame in frames]}
                    raw.write(json.dumps(record, default=json_default) + "\n")
                    raw.flush()
                    if sequence is not None and current != sequence + 1:
                        raise ValueError(f"KV event sequence gap：{sequence} → {current}")
                    if not isinstance(decoded, list) or len(decoded) < 2 or not isinstance(decoded[1], list):
                        raise ValueError("不符預期的 KVEventBatch 格式")
                    if any(not isinstance(event, dict) or "type" not in event for event in decoded[1]):
                        raise ValueError("KV event 缺少 type")
                    with self.lock:
                        self.events.extend(decoded[1])
                        self.last_received = time.monotonic()
                    sequence = current
        except Exception as error:
            # 背景執行緒的錯誤交回主執行緒，不接受不完整的 event stream。
            self.error = error
            self.ready.set()
        finally:
            socket.close()
            context.term()

    def check(self):
        if self.error is not None:
            raise RuntimeError(f"KV event 收集失敗：{self.error}") from self.error

    def drain(self):
        started = time.monotonic()
        while time.monotonic() - started < 2:
            self.check()
            with self.lock:
                last = self.last_received
            if time.monotonic() - started >= 0.3 and time.monotonic() - last >= 0.3:
                return
            time.sleep(0.05)
        raise TimeoutError("KV events 未能在兩秒內穩定")

    def mark(self):
        self.drain()
        with self.lock:
            return len(self.events)

    def since(self, cursor):
        self.drain()
        with self.lock:
            return summarize(self.events[cursor:])

    def require_stored_events(self):
        self.drain()
        with self.lock:
            if not any(event.get("type") == "BlockStored" for event in self.events):
                raise ValueError("暖機後未收到 BlockStored，不進行正式測試")

    def __enter__(self):
        self.thread.start()
        if not self.ready.wait(5):
            raise TimeoutError("KV event subscriber 未能啟動")
        self.check()
        time.sleep(0.3)
        return self

    def __exit__(self, *args):
        self.stop.set()
        self.thread.join(timeout=5)
        if self.thread.is_alive():
            raise RuntimeError("KV event subscriber 未結束")
        self.check()

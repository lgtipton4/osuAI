# websocket_handler.py
import websockets
import json
import asyncio
import threading

class WebSocketHandler:
    def __init__(self, url="ws://127.0.0.1:24050/ws"):
        self.url = url
        self.latest_hits = {"300": 0, "100": 0, "50": 0, "miss": 0}
        self._running = False
        self._thread = None
        self.map_length = 0
        self.current_time = -1

    def start(self):
        if not self._thread:
            self._running = True
            self._thread = threading.Thread(target=self._run_loop, daemon=True)
            self._thread.start()

    def stop(self):
        self._running = False

    def _run_loop(self):
        asyncio.run(self._connect_loop())

    def get_map_length(self):
        return self.map_length

    async def _connect_loop(self):
        while self._running:
            try:
                async with websockets.connect(self.url) as websocket:
                    while self._running:
                        msg = await websocket.recv()
                        data = json.loads(msg)
                        self.current_time = data["menu"]["bm"]["time"]["current"] / 1000
                        # print(self.current_time)
                        hits = data.get("gameplay", {}).get("hits", {})
                        self.latest_hits = {
                            "300": hits.get("300", 0),
                            "100": hits.get("100", 0),
                            "50": hits.get("50", 0),
                            "miss": hits.get("0", 0)
                        }
                        self.map_length = data["menu"]["bm"]["time"]["full"] / 1000
                        # print(self.map_length)


            except Exception as e:
                print(f"[WebSocket] Error: {e} - retrying in 1s")
                await asyncio.sleep(1)


async def main():
    ws = WebSocketHandler()
    ws.start()
    while True:
        # if ws.current_time >= -.056 and ws.current_time <= .056:
            print(ws.current_time)
        # print(ws.current_time)

if __name__ == "__main__":
    asyncio.run(main())
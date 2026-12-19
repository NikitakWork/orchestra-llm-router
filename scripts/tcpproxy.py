"""Minimal TCP forwarder: tcpproxy.py LISTEN_PORT TARGET_PORT (127.0.0.1). Used to kill a backend for real."""
import asyncio, sys
lp, tp = int(sys.argv[1]), int(sys.argv[2])
async def pipe(r,w):
    try:
        while (d:=await r.read(65536)): w.write(d); await w.drain()
    except Exception: pass
    finally:
        try: w.close()
        except Exception: pass
async def h(r,w):
    try: tr,tw=await asyncio.open_connection("127.0.0.1",tp)
    except Exception: w.close(); return
    await asyncio.gather(pipe(r,tw),pipe(tr,w))
async def main():
    s=await asyncio.start_server(h,"127.0.0.1",lp); await s.serve_forever()
asyncio.run(main())

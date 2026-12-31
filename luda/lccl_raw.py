"""Socket-only two-phase all-to-all payload ceiling for lccl_perf.

Uses LCCL only for rendezvous/timing summaries outside the measured region.
Each phase sends one rank's shard to every peer, matching all-reduce traffic.
"""
import concurrent.futures
import json
import os
import socket
import struct

import numpy as np


class RawTCP:
    def __init__(self, comm):
        self.comm = comm
        self.chunk = int(os.environ.get('LCCL_CHUNK', 512 * 1024))
        self.streams = int(os.environ.get('LCCL_STREAMS', 3))
        if self.chunk < 4 or self.chunk % 4 or self.chunk > 64 * 1024**2:
            raise ValueError('LCCL_CHUNK must be a multiple of 4 in [4, 67108864]')
        self.timeout = int(os.environ.get('LCCL_TIMEOUT_S', 10))
        self.sockets = {}
        mesh = os.environ.get('LUDA_LCCL_MESH')
        links = None
        if mesh:
            with open(mesh) as file:
                links = json.load(file)['links']

        def host(a, b):
            row = links[str(a)] if isinstance(links, dict) else links[a]
            return row[str(b)] if isinstance(row, dict) else row[b]

        def configure(s):
            s.settimeout(self.timeout)
            s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            for opt in (socket.SO_SNDBUF, socket.SO_RCVBUF):
                s.setsockopt(socket.SOL_SOCKET, opt, 8 * 1024**2)

        with socket.socket() as listener:
            listener.bind(('', 0))
            listener.listen(512)
            listener.settimeout(self.timeout)
            ports = comm.all_gather(np.array([listener.getsockname()[1]], np.float32))
            for peer in range(comm.rank + 1, comm.nranks):
                for stream in range(self.streams):
                    s = socket.socket()
                    configure(s)
                    if links:
                        s.bind((host(comm.rank, peer), 0))
                    s.connect((host(peer, comm.rank) if links else '127.0.0.1', int(ports[peer])))
                    s.sendall(struct.pack('!II', comm.rank, stream))
                    self.sockets[peer, stream] = s
            for _ in range(comm.rank * self.streams):
                s, _ = listener.accept()
                configure(s)
                h = bytearray(8)
                self.receive(s, memoryview(h))
                self.sockets[struct.unpack('!II', h)] = s
        self.pool = concurrent.futures.ThreadPoolExecutor(max_workers=max(1, 2 * len(self.sockets)))

    @staticmethod
    def receive(s, view):
        while view:
            n = s.recv_into(view)
            if not n:
                raise ConnectionError('raw TCP peer disconnected')
            view = view[n:]

    def prepare(self, nbytes):
        count = nbytes // 4
        sizes = [(count // self.comm.nranks + (r < count % self.comm.nranks)) * 4
                 for r in range(self.comm.nranks)]
        # Allocate and fault buffers before timing; identical payload on all ranks.
        self.source = bytearray(b'\x5a') * max(sizes)
        received = {p: bytearray(sizes[self.comm.rank]) for p in range(self.comm.nranks) if p != self.comm.rank}
        gathered = {p: bytearray(sizes[p]) for p in received}
        self.received = {key: received[key[0]] for key in self.sockets}
        self.gathered = {key: gathered[key[0]] for key in self.sockets}
        self.sizes = sizes

    def run(self):
        def send(key, size):
            view = memoryview(self.source)
            for off in range(key[1] * self.chunk, size, self.streams * self.chunk):
                self.sockets[key].sendall(view[off:min(off + self.chunk, size)])

        def recv(key, target):
            view = memoryview(target)
            for off in range(key[1] * self.chunk, len(view), self.streams * self.chunk):
                self.receive(self.sockets[key], view[off:off + self.chunk])

        for phase in (0, 1):
            futures = []
            for key in self.sockets:
                futures.append(self.pool.submit(send, key, self.sizes[key[0] if phase == 0 else self.comm.rank]))
                futures.append(self.pool.submit(recv, key, (self.received if phase == 0 else self.gathered)[key]))
            for f in futures:
                f.result()

    def verify(self):
        for buffers in (self.received, self.gathered):
            for key, buf in buffers.items():
                for off in range(key[1] * self.chunk, len(buf), self.streams * self.chunk):
                    part = buf[off:off + self.chunk]
                    if part != b'\x5a' * len(part):
                        return False
        return True

    def close(self):
        self.pool.shutdown()
        for s in self.sockets.values():
            s.close()

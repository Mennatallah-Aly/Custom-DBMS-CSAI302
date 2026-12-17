"""Run the same Raft node directly or in an independent spawned process."""

import multiprocessing
import os

from .model import Unavailable
from .raft import RaftPeer


def _serve(channel, args):
    peer = None
    try:
        peer = RaftPeer(*args)
        channel.send((True, os.getpid()))
        while True:
            method, arguments = channel.recv()
            if method == "close":
                break
            try:
                channel.send((True, getattr(peer, method)(*arguments)))
            except Exception as exc:
                channel.send((False, exc))
    except (EOFError, BrokenPipeError):
        pass
    except Exception as exc:
        channel.send((False, exc))
    finally:
        try:
            if peer is not None:
                peer.close()
        finally:
            channel.close()


class PeerEndpoint:
    def __init__(self, path, layout, node, processes):
        self.args = (path, layout, node)
        self.processes = processes
        self.peer = None
        self.process = None
        self.channel = None
        self.pid = None

    @property
    def running(self):
        return self.peer is not None or (self.process is not None and self.process.is_alive())

    def start(self):
        if self.running:
            return
        self.stop(crash=True)
        if not self.processes:
            self.peer = RaftPeer(*self.args)
            self.pid = os.getpid()
            return
        context = multiprocessing.get_context("spawn")
        parent, child = context.Pipe()
        process = context.Process(target=_serve, args=(child, self.args), daemon=True)
        try:
            process.start()
        except BaseException:
            child.close()
            parent.close()
            raise
        child.close()
        self.process = process
        self.channel = parent
        try:
            self.pid = self._receive()
        except BaseException:
            self.stop(crash=True)
            raise

    def _receive(self):
        try:
            if not self.channel.poll(30):
                raise Unavailable("replica response timed out")
            ok, result = self.channel.recv()
        except (EOFError, ConnectionError, OSError) as exc:
            raise Unavailable("replica pipe closed") from exc
        if not ok:
            raise result
        return result

    def call(self, method, *args):
        if self.peer is not None:
            return getattr(self.peer, method)(*args)
        if not self.running:
            raise Unavailable("replica is stopped")
        try:
            self.channel.send((method, args))
        except (EOFError, ConnectionError, OSError) as exc:
            raise Unavailable("replica pipe closed") from exc
        return self._receive()

    def stop(self, crash=False):
        if self.peer is not None:
            peer, self.peer = self.peer, None
            peer.close(crash=crash)
        if self.process is not None:
            if self.process.is_alive() and not crash:
                try:
                    self.channel.send(("close", ()))
                    self.process.join(5)
                except (BrokenPipeError, OSError):
                    pass
            if self.process.is_alive():
                self.process.terminate()
            self.process.join()
            self.process.close()
            self.channel.close()
            self.process = self.channel = None
        self.pid = None

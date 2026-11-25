"""Mac-native Nano worker. The VM submits atomic, capture-stamped grayscale frames."""
from pathlib import Path
from contextlib import closing
import os
import re
import select
import stat
import time

from backend import Nano
from wire import packet, receive, MAX_IMAGE, MAX_META

DIRECTORY = Path.home() / 'Library/Caches/com.woo.tb4-aruco-frames'
NAME = re.compile(r'frame-[a-zA-Z0-9_-]{6,64}\.req\Z')


def handle(request, nano):
    response = request.with_suffix('.reply')
    temporary = request.with_suffix('.writing')
    try:
        if time.time() - request.lstat().st_mtime > 60:
            request.unlink(missing_ok=True)
            return
        if response.exists():
            return
        fd = os.open(request, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        with os.fdopen(fd, 'rb') as stream:
            file = os.fstat(stream.fileno())
            if not stat.S_ISREG(file.st_mode) or file.st_size > MAX_IMAGE + MAX_META + 8:
                return
            meta, pixels = receive(stream)
        reply = {k:meta[k] for k in ('key','variant','shape')}
        h,w = meta['shape']
        started = time.monotonic()
        reply['markers'] = nano.markers(pixels, w, h)
        reply['ms'] = (time.monotonic()-started)*1000
        # The guest removes its request on timeout. Never serve another capture its result.
        if request.exists():
            with temporary.open('xb') as stream:
                stream.write(packet(reply))
            temporary.replace(response)
    except (OSError, EOFError, ValueError, TypeError, KeyError):
        pass
    finally:
        temporary.unlink(missing_ok=True)


def main():
    os.umask(0o077)
    DIRECTORY.mkdir(mode=0o700, parents=True, exist_ok=True)
    nano = Nano()
    nano.markers(bytes(128*128),128,128)
    descriptor = os.open(DIRECTORY, os.O_RDONLY)
    try:
        with closing(select.kqueue()) as watcher:
            watch = select.kevent(descriptor, filter=select.KQ_FILTER_VNODE,
                                  flags=select.KQ_EV_ADD | select.KQ_EV_CLEAR,
                                  fflags=select.KQ_NOTE_WRITE | select.KQ_NOTE_RENAME)
            watcher.control([watch], 0, 0)
            while True:
                for p in DIRECTORY.iterdir():
                    if NAME.fullmatch(p.name):
                        handle(p, nano)
                    elif re.fullmatch(r'frame-[a-zA-Z0-9_-]{6,64}\.(reply|processing|tmp|writing)',p.name):
                        try:
                            if time.time() - p.lstat().st_mtime > 60:p.unlink()
                        except FileNotFoundError:
                            pass
                watcher.control([], 1, 30.)
    finally:
        os.close(descriptor)


if __name__ == '__main__':
    main()

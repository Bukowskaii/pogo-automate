"""An OS lock on an open file. The OS drops it the moment the holding
process ends, however it ends."""

try:
    import msvcrt
except ImportError:  # not Windows
    msvcrt = None
    import fcntl

# Windows byte-range locks also block READS of the locked byte, so lock
# one far past any contents (locking beyond end-of-file is allowed).
_OFFSET = 1 << 20


def try_lock(f):
    try:
        if msvcrt:
            f.seek(_OFFSET)
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        return True
    except OSError:
        return False


def unlock(f):
    if msvcrt:
        f.seek(_OFFSET)
        msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
    else:
        fcntl.flock(f.fileno(), fcntl.LOCK_UN)

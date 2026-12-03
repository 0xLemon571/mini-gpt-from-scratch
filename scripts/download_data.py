"""Download Tiny Shakespeare (~1.1 MB, public-domain text) and verify its checksum."""

import hashlib
import sys
import urllib.request
from pathlib import Path

URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
SHA256 = "86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed"
DEST = Path(__file__).resolve().parent.parent / "data" / "tinyshakespeare.txt"


def main() -> int:
    if not DEST.exists():
        DEST.parent.mkdir(parents=True, exist_ok=True)
        print(f"downloading {URL}")
        urllib.request.urlretrieve(URL, DEST)
    digest = hashlib.sha256(DEST.read_bytes()).hexdigest()
    if digest != SHA256:
        print(f"checksum mismatch for {DEST}: {digest}", file=sys.stderr)
        return 1
    print(f"ok: {DEST} ({DEST.stat().st_size:,} bytes, sha256 verified)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

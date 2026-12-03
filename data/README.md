# Data

**Dataset:** Tiny Shakespeare: about 40,000 lines from Shakespeare's plays concatenated into one 1,115,394-character file
(65 distinct characters). The text is public domain. It was collected by Andrej Karpathy for
[char-rnn](https://github.com/karpathy/char-rnn).

The file is not committed. Fetch and verify it with:

```bash
python scripts/download_data.py
```

SHA-256: `86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed`

**Split:** contiguous. The first 90% of characters (1,003,854) are used for training and the last 10% (111,540) for
validation. Batches are drawn only from inside one split, so train and validation never share a token.

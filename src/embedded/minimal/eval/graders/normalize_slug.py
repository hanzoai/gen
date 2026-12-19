LETTERS = "abcdefghijklmnopqrstuvwxyz"


def noisy_word():
    word = "".join(R.choice(LETTERS) for _ in range(R.randint(1, 8)))
    return "".join(c.upper() if R.random() < 0.4 else c for c in word)


cases = ["  Hanzo   Gen "]
for _ in range(5):
    words = [noisy_word() for _ in range(R.randint(1, 4))]
    cases.append(" " * R.randint(0, 3) + (" " * R.randint(1, 3)).join(words) + " " * R.randint(0, 3))
version = call("app", "VERSION", attr=True)
if version.get("value") != "2.1.0":
    fail(f"VERSION gave {version}, want '2.1.0'")
for text in cases:
    got = call("app", "normalize_slug", text)
    want = "-".join(text.strip().lower().split())
    if got.get("value") != want:
        fail(f"normalize_slug({text!r}) gave {got}, want {want!r}")
done("GIT_FIX_OK")

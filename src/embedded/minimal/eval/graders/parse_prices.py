LETTERS = "abcdefghijklmnopqrstuvwxyz"


def word():
    return "".join(R.choice(LETTERS) for _ in range(R.randint(2, 8)))


def table():
    lines, want = ["item,price"], []
    for _ in range(R.randint(3, 7)):
        if R.random() < 0.15:
            lines.append("")
            continue
        price = f"{R.randint(1, 9999) / 100:.2f}"
        lines.append(f"{word()},{' ' if R.random() < 0.5 else ''}{price}")
        want.append(float(price))
    lines.insert(R.randint(1, len(lines)), "# " + word())
    return "\n".join(lines) + "\n", want


cases = [("item,price\nalpha,10.50\nbeta, 20.25\n# comment line\ngamma,9.25\n", [10.5, 20.25, 9.25])]
cases += [table() for _ in range(3)]
for text, want in cases:
    got = call("parser", "parse_prices", text)
    if got.get("value") != want:
        fail(f"parse_prices({text!r}) gave {got}, want {want}")
done("DEBUG_OK")

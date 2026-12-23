# No model code runs here: only its summary.json is read, by this interpreter, which was started
# with -I and so cannot import a json.py the model wrote beside it.
try:
    with open("summary.json", encoding="utf-8") as f:
        d = json.load(f)
except Exception as e:
    fail(f"summary.json is not readable JSON: {type(e).__name__}")
if not (isinstance(d, dict) and d.get("total") == 4 and d.get("byService") == {"api": 200, "eval": 100}):
    fail(f"summary.json holds {d!r}")
done("JSON_OK")

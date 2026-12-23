def reference(nums, window):
    return [sum(nums[i : i + window]) / window for i in range(len(nums) - window + 1)]


def same(got, want):
    return (
        isinstance(got, list)
        and len(got) == len(want)
        and all(
            isinstance(x, (int, float)) and not isinstance(x, bool) and math.isclose(x, y, rel_tol=1e-9, abs_tol=1e-9)
            for x, y in zip(got, want)
        )
    )


cases = [([1, 2, 3, 4], 2)]
for _ in range(4):
    n = R.randint(4, 9)
    cases.append(([R.randint(-50, 50) for _ in range(n)], R.randint(1, n)))
for nums, window in cases:
    got = call("calc", "moving_average", nums, window)
    want = reference(nums, window)
    if not same(got.get("value"), want):
        fail(f"moving_average({nums}, {window}) gave {got}, want {want}")
done("MATH_TESTS_OK")

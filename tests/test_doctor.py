from luda.doctor import _peers, verdicts


def test_peers_from_mesh():
    mesh = {"links": {"0": {"1": "10.88.2.1"}, "1": {"0": "10.88.2.2"}}}
    assert _peers(mesh, 0) == ["10.88.2.2"]
    assert _peers(mesh, 1) == ["10.88.2.1"]
    assert _peers(None, 0) == []


def _names(v):
    return {n: ok for n, ok, _ in v}


def test_verdicts_catch_todays_failures():
    bad = {"selfssh": "FAIL", "firewall": "on", "fwrule": "Block incoming connections",
           "reach_10.88.2.2": "FAIL", "free": "20", "compressor_gb": "74", "swap": "total = 1024.00M", "thermal": "2"}
    v = _names(verdicts(bad))
    assert v["compressor"] is None                      # warning only
    assert not any(ok for n, ok in v.items() if n != "compressor")


def test_verdicts_healthy():
    good = {"selfssh": "ok", "firewall": "on", "fwrule": "Allow incoming connections",
            "reach_10.88.2.2": "ok", "free": "65", "compressor_gb": "19", "swap": "x", "thermal": "1"}
    assert all(_names(verdicts(good)).values())
    assert _names(verdicts({"firewall": "off", "selfssh": "ok", "free": "90", "compressor_gb": "0",
                            "thermal": "0"}))["firewall"]

"""Offline tests of the known-object check: parsing, match rule, and failed-lookup handling."""
import pytest

from planet9 import known

SKYBOT = """# Flag: 1
# Ticket: 1
# Num | Name | RA(h) | DE(deg) | Class | Mv | Err(arcsec) | d(arcsec) | dRA | dDEC | Dg(ua) | Dh(ua)
 90377 | Sedna | 03 32 00.0000 | +06 46 00.000 | KBO>Detached | 21.0 | 0.050 | 0.400 | 0.1 | 0.1 | 86.2 | 87.1
 - | 2016 GX270 | 03 32 20.0000 | +06 50 00.000 | MB>Outer | 21.3 | 1.630 | 380.0 | 20.6 | -1.7 | 2.1 | 2.6
"""
SKYBOT_EMPTY = "# Flag: 0\n# Ticket: 2\n# No solar system object was found in the requested FOV\n"
MPC = """<html><pre>
The following objects, brighter than V = 26.0, were found in the 10.0-arcminute region around ...
 Object designation         R.A.      Decl.     V       Offsets     Motion/hr   Orbit
 (90377) Sedna           03 32 00.0 +06 46 00  21.0   0.0E   0.0N     0-     0-   27o  None needed.
         2025 HF33       03 31 42.9 +06 42 07  23.2   3.5W   4.3S    10+     7-    5o  Desirable.
 Number of objects checked = 1593504
</pre></html>"""
MPC_EMPTY = "<html>No known minor planets, brighter than V = 26.0, were found in the region.</html>"
POINT = (53.0, 6.7666667, 55433.56)   # 03 32 00.0 +06 46 00


def _serve(monkeypatch, skybot, mpc):
    def fake(url, timeout, retries=2, data=None):
        reply = mpc if data is not None else skybot
        if isinstance(reply, Exception):
            raise reply
        return reply
    monkeypatch.setattr(known, "_get", fake)
    monkeypatch.setattr(known.time, "sleep", lambda s: None)


def test_parsers_measure_separation_from_reported_place(monkeypatch):
    _serve(monkeypatch, SKYBOT, MPC)
    a = known.skybot_cone(*POINT)
    b = known.mpchecker(*POINT)
    assert a.status == b.status == "hits"
    assert a.hits[0].name == "90377 Sedna" and a.hits[0].sep_arcsec < 0.1
    assert b.hits[0].name == "(90377) Sedna" and b.hits[0].sep_arcsec < 0.1
    assert a.hits[1].sep_arcsec > 300 and b.hits[1].vmag == 23.2


def test_same_designation_at_two_epochs_is_a_match(monkeypatch):
    _serve(monkeypatch, SKYBOT, MPC)
    res = known.positive_control([POINT, (53.0, 6.7666667, 55440.0)], "Sedna")
    assert res["verdict"] == "match" and res["passed"]
    assert len(res["matches"]) == 1 and set(res["matches"][0]["sources"]) == {"skybot", "mpchecker"}


def test_empty_replies_are_clear(monkeypatch):
    _serve(monkeypatch, SKYBOT_EMPTY, MPC_EMPTY)
    res = known.check_track([POINT, (53.0, 6.7666667, 55440.0)])
    assert res["verdict"] == "clear" and res["n_errors"] == 0


@pytest.mark.parametrize("skybot,mpc", [
    (RuntimeError("timeout"), MPC_EMPTY),
    ("<html>502 Bad Gateway</html>", MPC_EMPTY),
    ("# Flag: -1\n", MPC_EMPTY),
    (SKYBOT_EMPTY, "<html>Service temporarily unavailable</html>"),
])
def test_failed_lookup_is_never_a_no_match(monkeypatch, skybot, mpc):
    _serve(monkeypatch, skybot, mpc)
    res = known.check_track([POINT])
    assert res["verdict"] == "incomplete" and res["n_errors"] == 1


def test_object_near_one_epoch_only_is_not_a_match(monkeypatch):
    calls = {"n": 0}

    def fake(url, timeout, retries=2, data=None):
        calls["n"] += 1
        return (SKYBOT if calls["n"] == 1 else SKYBOT_EMPTY) if data is None else MPC_EMPTY
    monkeypatch.setattr(known, "_get", fake)
    monkeypatch.setattr(known.time, "sleep", lambda s: None)
    res = known.check_track([POINT, (53.0, 6.7666667, 55440.0)])
    assert res["verdict"] == "clear" and not res["matches"]

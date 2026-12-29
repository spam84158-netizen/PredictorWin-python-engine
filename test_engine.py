from app import CrashRequest, MinesRequest, RoundIn, VerifyRequest, analyze_crash, analyze_mines, verify_round


def test_crash_analysis_and_backtest():
    # Génère 80 valeurs déterministes pour tester le backtest walk-forward
    vals = [1.0 + ((i * 37) % 100) / 12.0 for i in range(80)]
    req = CrashRequest(
        game="lucky-jet",
        rtp=0.97,
        target=3.0,
        rounds=[RoundIn(value=v, at=1_800_000_000_000 + i * 20_000) for i, v in enumerate(vals)],
    )
    res = analyze_crash(req)
    assert res["n"] == 80
    assert res["cadence"]["measured"] is True
    assert res["cadence"]["seconds"] == 20.0
    assert res["backtest"]["usable"] is True
    assert res["backtest"]["evaluated"] == 50
    assert res["chiSquaredUniformity"]["usable"] is True


def test_verify_round_spribe_and_hmac():
    r1 = verify_round(
        VerifyRequest(
            scheme="spribe-aviator",
            serverSeed="server-demo-seed",
            clientSeeds=["c1", "c2", "c3"],
        )
    )
    assert r1["multiplier"] >= 1.0
    assert len(r1["hashHex"]) == 128

    r2 = verify_round(
        VerifyRequest(
            scheme="hmac-sha256-crash",
            serverSeed="server-demo-seed",
            clientSeeds=["client-demo"],
            nonce=1,
            houseEdge=0.03,
        )
    )
    assert r2["multiplier"] >= 1.0
    assert len(r2["hashHex"]) == 64


def test_advanced_and_hash_chain():
    import hashlib
    import random

    from app import AdvancedRequest, HashChainRequest, StrategyIn, analyze_advanced, verify_hash_chain

    rnd = random.Random(3)
    vals = [max(1.0, int(0.97 / max(rnd.random(), 1e-9) * 100) / 100) for _ in range(1500)]
    res = analyze_advanced(AdvancedRequest(values=vals, mcSims=200, strategy=StrategyIn(kind="martingale")))
    assert res["n"] == 1500
    assert res["ljungBox"]["dependent"] is False
    assert res["rtp"]["low"] < res["rtp"]["high"]
    assert all(e["kelly"] == 0 or e["evObserved"] > 0 for e in res["edges"])
    chain = ["terminal"]
    for _ in range(4):
        chain.append(hashlib.sha256(chain[-1].encode()).hexdigest())
    assert verify_hash_chain(HashChainRequest(hashesNewestFirst=chain))["valid"] is True
    chain[2] = "0" * 64
    assert verify_hash_chain(HashChainRequest(hashesNewestFirst=chain))["valid"] is False


def test_mines_exact_probability_without_cell_prediction():
    import math

    result = analyze_mines(MinesRequest(mineCount=3, pickCount=2))
    expected = math.comb(22, 2) / math.comb(25, 2)
    assert result["safeProbability"] == expected
    assert result["predictsCells"] is False
    assert result["model"] == "uniform_without_replacement"

def test_mines_rejects_unsupported_mine_count():
    from fastapi import HTTPException

    try:
        analyze_mines(MinesRequest(mineCount=20, pickCount=1))
    except HTTPException as exc:
        assert exc.status_code == 422
    else:
        raise AssertionError("Mines Classic must reject unsupported mine counts")

if __name__ == "__main__":
    test_crash_analysis_and_backtest()
    test_verify_round_spribe_and_hmac()
    test_advanced_and_hash_chain()
    test_mines_exact_probability_without_cell_prediction()
    test_mines_rejects_unsupported_mine_count()
    print("PYTHON ENGINE TESTS PASSED")

from fastapi.testclient import TestClient

from cashout_guard.api.app import create_app
from cashout_guard.mcp_server.server import TOOL_NAMES, mcp


def test_decide_idempotency_and_errors(boot):
    with TestClient(create_app(boot)) as client:
        acc = boot.dataset.accounts[0]
        body = {"cashout_id": "api_test_1", "account_id": acc.account_id, "amount": 7.5,
                "payout_instrument": "wal_api", "device_id": acc.device_id, "ip": acc.ip,
                "requested_at": boot.service.store.clock.isoformat()}
        first = client.post("/v1/cashouts/decide", json=body)
        assert first.status_code == 200 and first.json()["policy_version"] == "v1"
        again = client.post("/v1/cashouts/decide", json=body)
        assert again.json() == first.json()
        conflict = client.post("/v1/cashouts/decide", json={**body, "amount": 1.0})
        assert conflict.status_code == 409
        too_big = client.post("/v1/cashouts/decide", json={**body, "cashout_id": "big", "amount": 1e9})
        assert too_big.status_code == 422
        naive = client.post("/v1/cashouts/decide",
                            json={**body, "cashout_id": "naive", "requested_at": "2026-05-01T10:00:00"})
        assert naive.status_code == 422
        ghost = client.post("/v1/cashouts/decide", json={**body, "cashout_id": "x", "account_id": "nope"})
        assert ghost.status_code == 404
        assert client.get("/v1/cashouts/api_test_1").status_code == 200
        queue = client.get("/v1/review-queue?limit=5").json()
        held = queue[0]["cashout_id"]
        assert client.post(f"/v1/copilot/{held}").json()["claims"]
        reviewed = client.post(f"/v1/cashouts/{held}/review", json={"outcome": "reject", "reviewer": "t"})
        assert reviewed.status_code == 200 and reviewed.json()["outcome"] == "reject"
        assert client.post(f"/v1/cashouts/{held}/review", json={"outcome": "release"}).status_code == 409
        assert held not in {r["cashout_id"] for r in client.get("/v1/review-queue?limit=500").json()}
        assert client.get("/").status_code == 200


def test_reports_endpoint_only_serves_known_reports(boot):
    with TestClient(create_app(boot)) as client:
        for name in ["..%2F..%2Fpyproject", "C:%5CWindows%5Cwin", "eval%00"]:
            assert client.get(f"/v1/reports/{name}").status_code == 404


def test_mcp_exposes_read_only_tools():
    import asyncio
    names = {t.name for t in asyncio.run(mcp.list_tools())}
    assert names == set(TOOL_NAMES)
    assert not {"decide", "approve", "block"} & names

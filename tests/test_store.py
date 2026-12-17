from tests.conftest import account, cashout


def test_burst_on_one_device_links(store):
    for i, h in enumerate([0, 1, 2]):
        store.add_account(account(f"a{i}", h, device="farm_phone"))
    assert store.group_members("a0") == ["a0", "a1", "a2"]
    assert store.group_id("a0") is not None


def test_household_spread_over_weeks_is_not_linked(store):
    store.add_account(account("kid1", 0, device="tablet"))
    store.add_account(account("kid2", 24 * 20, device="tablet"))
    assert store.group_id("kid1") is None


def test_shared_ip_never_links(store):
    store.add_account(account("o1", 0, device="d1", ip="office"))
    store.add_account(account("o2", 1, device="d2", ip="office"))
    assert store.group_id("o1") is None


def test_wallet_links_at_cashout_and_counts_for_the_request(store):
    store.add_account(account("r1", 0, device="d1"))
    store.add_account(account("r2", 5, device="d2"))
    store.record_cashout(cashout("c1", "r1", 10, wallet="w"))
    snap = store.snapshot(cashout("c2", "r2", 11, wallet="w"))
    # r2 is not linked yet, but the wallet on its own request links it to r1
    assert snap.wallet_shared_count == 1
    assert snap.linked_accounts == 1 and snap.linked_cashouts == 1
    store.record_cashout(cashout("c2", "r2", 11, wallet="w"))
    assert store.group_members("r1") == ["r1", "r2"]


def test_referral_links_within_window(store):
    store.add_account(account("p", 0, device="d1"))
    store.add_account(account("c", 3, device="d2", referred_by="p"))
    assert store.group_members("p") == ["c", "p"]
    assert store.snapshot(cashout("x", "p", 5, wallet="wp")).referral_children == 1


def test_snapshot_does_not_count_itself(store):
    store.add_account(account("a", 0, device="d"))
    snap = store.snapshot(cashout("c1", "a", 5, wallet="w"))
    assert snap.prior_cashouts == 0 and snap.wallet_shared_count == 0

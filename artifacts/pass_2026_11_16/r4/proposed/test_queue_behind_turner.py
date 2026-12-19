def test_a_car_behind_a_turner_from_its_own_lane_is_not_a_deadlock_member():
    """The car ahead has committed its turn out of this lane and stalled on
    the arc (seed 42: stopped there by a pedestrian, then rolled back). The
    follower is queued behind it, not deadlocked with it: no creep grant
    (measured before: crept from 5.0 m to 0.45 m). A car held by a turner
    from ANOTHER lane is still arbitrated as before."""
    eng, L, stop = bp.setup(se, rn)
    lead = bp.add(se, eng, "lead", SIGNAL_FRONT_BUMPER_GAP_M + 2.25, stop, 0.0)
    back = bp.add(se, eng, "back", SIGNAL_FRONT_BUMPER_GAP_M + 2.25 + 4.5
                  + QUEUE_STANDSTILL_GAP_M, stop, 0.0)
    for v in (lead, back):
        v.stall_time = 60.0
    eng._blocking_sources = {"back": {"lead": 0.45}, "lead": {"back": 0.45}}
    factors = {"back": 0.0, "lead": 0.0}
    # The arc below is a marker, not geometry: keep the leader drawn where
    # it stands (an unstarted arc is drawn there anyway).
    lead_pose = eng._resolve_vehicle_pose(lead)
    real_pose = eng._resolve_vehicle_pose
    eng._resolve_vehicle_pose = lambda v: lead_pose if v is lead else real_pose(v)

    def members(from_lane):
        lead.turn_arc = {"from_lane": from_lane, "start_t": lead.position,
                         "end_t": lead.position + 0.01}
        lead.creep_claim = back.creep_claim = None
        eng._resolve_deadlocks(DT, factors, {})
        return {m for g in eng._deadlock_groups for m in g["members"]}

    assert "back" not in members(bp.LANE)
    assert "back" in members("some_other_lane")

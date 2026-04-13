def check_hmm_viability_cables(
    cables_with_ID,
    cable_dates,
    delta_t_days = 30,
    min_cables   = 3,
    n_walkers    = 300,
    max_steps    = 30,
    train_ratio  = 0.7,
    k_max        = 20,
    seed         = 42,
):
    """
    Tests HMM viability on diplomatic cable data.

    TRAJECTORY DEFINITION:
        A cable is sent FROM entity A TO {B, C, D}.
        The token moves: A → B (or C or D, one recipient).
        If B then sends another cable within delta_t days,
        the token follows: B → next_recipient.
        And so on.

    Node      = diplomatic entity (embassy, office, city)
    Hyperedge = full cable distribution list {sender ∪ recipients}
    Hidden state at step t = full cable that produced hop t→t+1

    Memory kernel tests:
        Knowing the full distribution list of the current cable
        predicts who the next cable goes to, beyond knowing
        who the current sender typically contacts.
    """
    rng = np.random.default_rng(seed)

    # ── 1. Parse cables into structured format ─────────────────
    # posts[idx] = (timestamp_int, frozenset_all, sender, frozenset_receivers)
    print("Parsing cables...")
    posts = []  # (t, all_entities, sender, receivers)

    for cable_id, entity_dict in cables_with_ID.items():
        t = cable_dates.get(cable_id)
        if t is None:
            continue
        t_int = t.toordinal() if hasattr(t, 'toordinal') else int(t)

        # Separate senders and receivers
        senders   = frozenset(e for e, dirs in entity_dict.items()
                              if 'From' in dirs)
        receivers = frozenset(e for e, dirs in entity_dict.items()
                              if 'To' in dirs)
        all_ents  = senders | receivers

        if len(senders) == 0 or len(receivers) == 0 or len(all_ents) < 2:
            continue

        posts.append((t_int, all_ents, senders, receivers))

    posts.sort(key=lambda x: x[0])
    print(f"Valid cables             : {len(posts)}")

    # ── 2. Build per-entity timeline ───────────────────────────
    # by_sender[v]   = sorted [(t, post_idx)] — cables WHERE v IS SENDER
    # by_entity[v]   = sorted [(t, post_idx)] — ALL cables containing v
    by_sender = defaultdict(list)
    by_entity = defaultdict(list)

    for idx, (t, all_ents, senders, receivers) in enumerate(posts):
        for s in senders:
            by_sender[s].append((t, idx))
        for e in all_ents:
            by_entity[e].append((t, idx))

    for d in [by_sender, by_entity]:
        for k in d:
            d[k].sort(key=lambda x: x[0])

    print(f"Unique entities          : {len(by_entity)}")

    # ── 3. Quick diagnostics ───────────────────────────────────
    degree     = np.array([len(v) for v in by_entity.values()])
    frac_multi = (degree > 1).mean()
    print(f"frac_multi               : {frac_multi:.4f}")
    print(f"Mean cables/entity       : {degree.mean():.1f}")
    print(f"Max  cables/entity       : {degree.max()}")

    # Pairwise entropy — higher means weaker null = better for HMM
    cooc = defaultdict(lambda: defaultdict(int))
    for _, all_ents, _, _ in posts:
        ents = list(all_ents)
        for a in ents:
            for b in ents:
                if a != b:
                    cooc[a][b] += 1

    entropies = []
    for v, counts in cooc.items():
        total = sum(counts.values())
        probs = np.array(list(counts.values())) / total
        entropies.append(-np.sum(probs * np.log(probs + 1e-300)))
    print(f"Mean pairwise entropy    : {np.mean(entropies):.2f}")
    print("  (higher → weaker null → better for HMM)")

    # ── 4. Extract trajectories ────────────────────────────────
    # Rule: token moves SENDER → one RECEIVER
    #       then waits for that receiver to SEND a cable within delta_t
    #       then moves to one of THAT cable's receivers
    print(f"\nExtracting trajectories (delta_t={delta_t_days} days)...")

    active_senders = [s for s in by_sender
                      if len(by_sender[s]) >= min_cables]
    print(f"Active senders           : {len(active_senders)}")

    trajectories = []

    for _ in range(n_walkers):
        start = rng.choice(active_senders)
        events = by_sender[start]

        if len(events) < 2:
            continue

        # Pick random starting cable where start is sender
        evt_idx           = int(rng.integers(len(events) - 1))
        t_curr, p_idx     = events[evt_idx]
        _, all_ents, senders_curr, receivers_curr = posts[p_idx]

        if not receivers_curr:
            continue

        # Token moves: sender → one random receiver
        current_node  = rng.choice(list(receivers_curr))
        current_time  = t_curr
        current_group = all_ents  # full cable = hidden state

        traj   = [start, current_node]
        groups = [all_ents]           # group that produced hop start→node
        times  = [t_curr, t_curr]

        for _ in range(max_steps - 2):
            # Find next cable where current_node IS THE SENDER
            # within delta_t_days after current_time
            sender_events = by_sender.get(current_node, [])

            # Binary search: first sender event STRICTLY after current_time
            lo, hi = 0, len(sender_events)
            while lo < hi:
                mid = (lo + hi) // 2
                if sender_events[mid][0] <= current_time:
                    lo = mid + 1
                else:
                    hi = mid

            if lo >= len(sender_events):
                break   # current_node never sends again

            t_next, next_p_idx = sender_events[lo]

            # Delta_t constraint
            if t_next - current_time > delta_t_days:
                break

            _, next_all, next_senders, next_receivers = posts[next_p_idx]

            if not next_receivers:
                break

            # Token moves: current_node → one random receiver of next cable
            next_node = rng.choice(list(next_receivers))

            traj.append(next_node)
            groups.append(next_all)   # full cable = hidden state (from data)
            times.append(t_next)      # real timestamp

            current_node  = next_node
            current_time  = t_next
            current_group = next_all

        if len(traj) >= 5:
            trajectories.append({
                'traj'  : traj,
                'groups': groups,
                'times' : times,
            })

    print(f"Trajectories extracted   : {len(trajectories)}")
    if not trajectories:
        print("No trajectories. Try larger delta_t or lower min_cables.")
        return None

    lengths = [len(t['traj']) for t in trajectories]
    print(f"Mean traj length         : {np.mean(lengths):.1f}")

    # Overlap diagnostic
    c_dist = defaultdict(int)
    for td in trajectories:
        for s in range(len(td['groups']) - 1):
            c = len(td['groups'][s] & td['groups'][s+1])
            c_dist[c] += 1
    total_c = sum(c_dist.values())
    print("\nOverlap c between consecutive cable groups:")
    for c in sorted(c_dist):
        label = ('impossible'           if c == 0 else
                 'trivial (walker only)' if c == 1 else
                 'REAL SIGNAL')
        print(f"  c={c}: {c_dist[c]/total_c:.3f}  [{label}]")

    # ── 5. Train / test split ─────────────────────────────────
    perm        = rng.permutation(len(trajectories))
    split       = int(train_ratio * len(trajectories))
    train_trajs = [trajectories[i] for i in perm[:split]]
    test_trajs  = [trajectories[i] for i in perm[split:]]
    print(f"\nTrain: {len(train_trajs)}  Test: {len(test_trajs)}")

    # ── 6. Learn T[k,l,c] ─────────────────────────────────────
    T_learned, counts = learn_T_from_trajectories(train_trajs, k_max=k_max)

    # ── 7. Three-way evaluation ────────────────────────────────
    # Reuse evaluate_coauthorship_causal_fast — identical structure
    # by_author = by_sender here: v's "papers" = cables where v is SENDER
    avg_hmm, avg_null = evaluate_coauthorship_causal_fast(
        test_trajectories  = test_trajs,
        train_trajectories = train_trajs,
        posts              = [(t, all_e) for t, all_e, _, _ in posts],
        by_author          = by_sender,   # only sender cables for routing
        T_learned          = T_learned,
        k_max              = k_max,
    )

    delta_learned, delta_oracle = evaluate_three_way(
        test_trajectories  = test_trajs,
        train_trajectories = train_trajs,
        posts              = [(t, all_e) for t, all_e, _, _ in posts],
        by_author          = by_sender,
        T_learned          = T_learned,
        k_max              = k_max,
    )

    # ── 8. Final verdict ──────────────────────────────────────
    print(f"\n{'='*60}")
    print(f"  VIABILITY SUMMARY  (delta_t={delta_t_days} days)")
    print(f"{'='*60}")
    print(f"  frac_multi           : {frac_multi:.4f}")
    print(f"  Mean entropy         : {np.mean(entropies):.2f}")
    print(f"  c>1 fraction         : "
          f"{sum(v for c,v in c_dist.items() if c>1)/max(total_c,1):.3f}")
    print(f"  Delta learned        : {delta_learned:+.4f}")
    print(f"  Delta oracle         : {delta_oracle:+.4f}")

    if delta_oracle <= 0:
        print(f"\n  VERDICT: Failure A — no group signal at delta_t={delta_t_days}d")
    elif delta_learned <= 0:
        print(f"\n  VERDICT: Failure B — signal exists, T poorly estimated")
        print(f"           Increase n_walkers or train_ratio")
    else:
        print(f"\n  VERDICT: HMM JUSTIFIED at delta_t={delta_t_days}d ✓")

    return {
        'delta_learned' : delta_learned,
        'delta_oracle'  : delta_oracle,
        'frac_multi'    : frac_multi,
        'mean_entropy'  : float(np.mean(entropies)),
        'c_distribution': dict(c_dist),
        'trajectories'  : trajectories,
        'T_learned'     : T_learned,
        'train_trajs'   : train_trajs,
        'test_trajs'    : test_trajs,
    }
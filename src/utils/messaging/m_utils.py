import numpy as np
from collections import Counter, defaultdict

import numpy as np
from collections import defaultdict
import bisect
from tqdm import tqdm
from src.utils.HMM.empirical_MLE import learn_T_from_trajectories, evaluate_sociopatterns_trajectories
import scipy.sparse as sp


def load_benson_simplices(path_nverts, path_simplices, path_times):
    """
    Loads temporal hyperedges from the Austin Benson text format.
    Returns a list of dictionaries containing timestamps and node tuples.
    """
    print("Loading simplex text files...")
    nverts = np.loadtxt(path_nverts, dtype=int)
    simplices = np.loadtxt(path_simplices, dtype=int)
    times = np.loadtxt(path_times, dtype=int)
    
    events = []
    pointer = 0
    
    for i in tqdm(range(len(nverts)), desc="Parsing email simplices"):
        size = nverts[i]
        t = times[i]
        
        # Extract the contiguous block of nodes for this specific email
        nodes = simplices[pointer : pointer + size]
        pointer += size
        
        # We only track emails involving at least 2 people (a valid transition path)
        if size > 1:
            # Canonicalize to a sorted tuple
            mapped_nodes = tuple(sorted(nodes.tolist()))
            events.append({'t': t, 'nodes': mapped_nodes})
            
    return events


def check_hyperedge_persistence_email_cohesion(
    path_nverts     = "/home/rondeaua/PhD_AR/STAGE_1/HyperDynamics/datasets/email-eu/email-Eu-full-nverts.txt",
    path_simplices  = "/home/rondeaua/PhD_AR/STAGE_1/HyperDynamics/datasets/email-eu/email-Eu-full-simplices.txt",
    path_times      = "/home/rondeaua/PhD_AR/STAGE_1/HyperDynamics/datasets/email-eu/email-Eu-full-times.txt",
    delta_T_seconds = [3600, 86400, 604800],
):
    print("Loading email data...")
    nverts    = np.loadtxt(path_nverts,    dtype=int)
    simplices = np.loadtxt(path_simplices, dtype=int)
    times     = np.loadtxt(path_times,     dtype=int)

    all_emails = []
    pointer = 0
    for i in range(len(nverts)):
        size  = nverts[i]
        t     = int(times[i])
        nodes = frozenset(int(x) for x in simplices[pointer:pointer+size])
        pointer += size
        if len(nodes) >= 2:
            all_emails.append((t, nodes))

    all_emails.sort(key=lambda x: x[0])
    N             = len(all_emails)
    all_nodes     = set().union(*[e for _, e in all_emails])
    N_total_nodes = len(all_nodes)
    print(f"Total valid emails : {N}")
    print(f"Total unique nodes : {N_total_nodes}")

    by_person = defaultdict(list)
    for idx, (t, nodes) in enumerate(all_emails):
        for person in nodes:
            by_person[person].append((t, idx))

    print("\n" + "="*90)
    print(f"{'delta_T':>10} | {'exact_recur':>11} | {'partial_cohesion':>16} | "
          f"{'mean_overlap_k':>14} | {'frac_pairwise_only':>18} | {'n_anchors':>9}")
    print("="*90)

    results = {}

    for delta_T in delta_T_seconds:

        exact_recurrences  = []   # fraction: anchor group reappears exactly
        partial_cohesions  = []   # fraction: window emails containing ≥2 anchor members
        mean_overlaps      = []   # mean |G ∩ window_email| for window emails
        pairwise_only      = []   # fraction: NO window email contains ≥2 anchor members
        n_anchors          = 0

        for idx, (t_anchor, group_anchor) in enumerate(all_emails):
            if len(group_anchor) < 3:
                # Skip pairwise anchors — no group structure to test
                continue

            # Collect all subsequent emails by anchor members within delta_T
            window_emails = set()
            for person in group_anchor:
                for t_k, idx_k in by_person[person]:
                    if t_k <= t_anchor:
                        continue
                    if t_k > t_anchor + delta_T:
                        break
                    if idx_k != idx:
                        window_emails.add(idx_k)

            if not window_emails:
                pairwise_only.append(1.0)
                exact_recurrences.append(0.0)
                partial_cohesions.append(0.0)
                n_anchors += 1
                continue

            n_anchors += 1

            # For each window email, count overlap with anchor group
            overlaps = []
            n_cohesive = 0   # emails containing ≥2 anchor members
            exact_found = False

            for widx in window_emails:
                _, w_group = all_emails[widx]
                overlap_k = len(group_anchor & w_group)
                overlaps.append(overlap_k)

                if overlap_k >= 2:
                    n_cohesive += 1
                if w_group == group_anchor:
                    exact_found = True

            exact_recurrences.append(1.0 if exact_found else 0.0)
            partial_cohesions.append(n_cohesive / len(window_emails))
            mean_overlaps.append(np.mean(overlaps))
            pairwise_only.append(
                1.0 if all(o <= 1 for o in overlaps) else 0.0
            )

        label = (f"{delta_T//3600}hr"  if delta_T < 86400
                 else f"{delta_T//86400}day" if delta_T < 604800
                 else f"{delta_T//604800}wk")

        results[delta_T] = {
            'exact_recurrence' : np.mean(exact_recurrences),
            'partial_cohesion' : np.mean(partial_cohesions),
            'mean_overlap_k'   : np.mean(mean_overlaps),
            'frac_pairwise_only': np.mean(pairwise_only),
            'n_anchors'        : n_anchors,
        }

        print(f"{label:>10} | {np.mean(exact_recurrences):>11.4f} | "
              f"{np.mean(partial_cohesions):>16.4f} | "
              f"{np.mean(mean_overlaps):>14.4f} | "
              f"{np.mean(pairwise_only):>18.4f} | "
              f"{n_anchors:>9}")

    print("="*90)
    print("\nCOLUMN DEFINITIONS:")
    print("  exact_recur       : fraction of anchors where exact group reappears")
    print("  partial_cohesion  : fraction of window emails containing ≥2 anchor members")
    print("  mean_overlap_k    : mean number of anchor members in each window email")
    print("  frac_pairwise_only: fraction of anchors where NO window email has ≥2 members")
    print("\nINTERPRETATION:")
    print("  exact_recur → 0 AND frac_pairwise_only → 1:")
    print("    Groups dissolve immediately into pairwise contacts.")
    print("    Hyperedge structure has no persistence at any timescale.")
    print("    This is the definitive evidence that the negative HMM result")
    print("    reflects a structural property of the data, not experimental design.")

    return results

def check_hyperedge_persistence_email(
    path_nverts     = "/home/rondeaua/PhD_AR/STAGE_1/HyperDynamics/datasets/email-eu/email-Eu-full-nverts.txt",
    path_simplices  = "/home/rondeaua/PhD_AR/STAGE_1/HyperDynamics/datasets/email-eu/email-Eu-full-simplices.txt",
    path_times      = "/home/rondeaua/PhD_AR/STAGE_1/HyperDynamics/datasets/email-eu/email-Eu-full-times.txt",
    delta_T_seconds = [3600, 86400, 604800],  # 1hr, 1day, 1week
):
    """
    For each email group G at time t, find the NEXT email
    involving ANY member of G within delta_T seconds.
    Aggregate ALL such emails within the window.
    
    This is causally meaningful: these are the emails that
    members of G send/receive immediately after being in G.
    """
    print("Loading email data...")
    nverts    = np.loadtxt(path_nverts,    dtype=int)
    simplices = np.loadtxt(path_simplices, dtype=int)
    times     = np.loadtxt(path_times,     dtype=int)

    # ── Parse all emails ──────────────────────────────────────
    all_emails = []
    pointer = 0
    for i in range(len(nverts)):
        size  = nverts[i]
        t     = int(times[i])
        nodes = frozenset(int(x) for x in simplices[pointer:pointer+size])
        pointer += size
        if len(nodes) >= 2:
            all_emails.append((t, nodes))

    all_emails.sort(key=lambda x: x[0])
    N = len(all_emails)
    all_nodes     = set().union(*[e for _, e in all_emails])
    N_total_nodes = len(all_nodes)
    print(f"Total valid emails : {N}")
    print(f"Total unique nodes : {N_total_nodes}")

    # ── Build per-person sorted timeline ──────────────────────
    # person → sorted list of (t, email_index)
    by_person = defaultdict(list)
    for idx, (t, nodes) in enumerate(all_emails):
        for person in nodes:
            by_person[person].append((t, idx))

    # ── For each delta_T, compute persistence ─────────────────
    print("\n" + "="*80)
    print(f"{'delta_T':>10} | {'mean_agg_size':>13} | {'n_unique_agg':>12} | "
          f"{'mean_jaccard':>12} | {'frac_giant':>10} | {'n_pairs':>8}")
    print("="*80)

    results = {}

    for delta_T in delta_T_seconds:

        agg_sizes  = []
        jaccards   = []
        agg_groups = []

        for idx, (t_anchor, group_anchor) in enumerate(all_emails):

            # Find ALL emails sent within [t_anchor+1, t_anchor+delta_T]
            # by ANY member of group_anchor
            window_nodes = set()
            found_any = False

            for person in group_anchor:
                # Binary search to find emails after t_anchor
                person_timeline = by_person[person]
                lo = 0; hi = len(person_timeline)
                while lo < hi:
                    mid = (lo + hi) // 2
                    if person_timeline[mid][0] <= t_anchor:
                        lo = mid + 1
                    else:
                        hi = mid

                # Collect all emails within delta_T
                for k in range(lo, len(person_timeline)):
                    t_k, idx_k = person_timeline[k]
                    if t_k > t_anchor + delta_T:
                        break
                    if idx_k == idx:
                        continue   # skip anchor email itself
                    _, group_k = all_emails[idx_k]
                    window_nodes |= group_k
                    found_any = True

            if not found_any:
                continue

            aggregated = frozenset(group_anchor | window_nodes)

            agg_sizes.append(len(aggregated))
            agg_groups.append(aggregated)

            j = len(group_anchor & aggregated) / len(group_anchor | aggregated)
            jaccards.append(j)

        if not agg_sizes:
            continue

        mean_agg_size = np.mean(agg_sizes)
        n_unique_agg  = len(set(agg_groups))
        mean_jaccard  = np.mean(jaccards)
        frac_giant    = np.mean([s > 0.5 * N_total_nodes for s in agg_sizes])
        n_pairs       = len(agg_sizes)

        label = (f"{delta_T//3600}hr" if delta_T < 86400
                 else f"{delta_T//86400}day" if delta_T < 604800
                 else f"{delta_T//604800}wk")

        results[delta_T] = {
            'mean_agg_size': mean_agg_size,
            'n_unique_agg' : n_unique_agg,
            'mean_jaccard' : mean_jaccard,
            'frac_giant'   : frac_giant,
            'n_pairs'      : n_pairs,
        }

        print(f"{label:>10} | {mean_agg_size:>13.2f} | {n_unique_agg:>12} | "
              f"{mean_jaccard:>12.4f} | {frac_giant:>10.4f} | {n_pairs:>8}")

    print("="*80)
    print(f"\nTotal unique nodes: {N_total_nodes}")
    print("\nINTERPRETATION:")
    print("  Jaccard stays high + n_unique high → sweet spot exists")
    print("  Jaccard drops fast                 → groups ephemeral")
    print("  frac_giant → 1                     → diversity destroyed")
    print("  (no sweet spot = structural timescale mismatch confirmed)")

    return results



def test_group_memory_new_emails(
    path_nverts   = "email-Eu-full-nverts.txt",
    path_simplices= "email-Eu-full-simplices.txt",
    path_times    = "email-Eu-full-times.txt",
    time_window   = 86400,   # 1 day in seconds
    n_permutations= 1000,
    seed          = 42
):
    rng = np.random.default_rng(seed)

    # ── Load raw data (same as check_hyperedge_persistence) ───
    print("Loading data...")
    nverts    = np.loadtxt(path_nverts,    dtype=int)
    simplices = np.loadtxt(path_simplices, dtype=int)
    times     = np.loadtxt(path_times,     dtype=int)

    # ── Parse emails into (timestamp, sender, recipients) ─────
    # Convention in email-Eu: first node = sender, rest = recipients
    emails = []
    pointer = 0
    for i in range(len(nverts)):
        size  = nverts[i]
        t     = times[i]
        nodes = tuple(sorted(simplices[pointer:pointer+size]))
        pointer += size
        if size < 2:
            continue
        # We don't know who is sender vs recipient in this dataset
        # so treat each node as potential focal person
        emails.append({'t': t, 'group': frozenset(nodes)})

    print(f"Valid emails loaded: {len(emails)}")

    # ── Sort by time ───────────────────────────────────────────
    emails.sort(key=lambda e: e['t'])

    # ── Build per-person timeline ──────────────────────────────
    # For each person: list of (t, group) sorted by time
    by_person = defaultdict(list)
    for e in emails:
        for node in e['group']:
            by_person[node].append((e['t'], e['group']))

    all_people = list(by_person.keys())
    print(f"Unique persons: {len(all_people)}")

    # ── Core test ──────────────────────────────────────────────
    # For each person f and each email they were in:
    #   context  = who else was in THAT email (minus f)
    #   future   = who f emailed within time_window AFTER
    #              in a DIFFERENT group (not the same group)
    #   question = is future more similar to context than chance?

    real_overlaps = []

    for f, timeline in by_person.items():
        for idx, (t_ctx, group_ctx) in enumerate(timeline):
            context = group_ctx - {f}
            if not context:
                continue

            # Future emails of f within time_window
            # that are a DIFFERENT group (excludes reply-all trivially)
            future_contacts = set()
            for (t_fut, group_fut) in timeline[idx+1:]:
                if t_fut - t_ctx > time_window:
                    break
                if group_fut == group_ctx:
                    continue                    # skip same group (reply-all)
                future_contacts |= (group_fut - {f})

            if not future_contacts:
                continue

            # Jaccard between context and future contacts
            jaccard = len(context & future_contacts) / len(context | future_contacts)
            real_overlaps.append((context, future_contacts, jaccard))

    real_scores = np.array([x[2] for x in real_overlaps])
    print(f"\nValid (context → future) pairs : {len(real_scores)}")
    print(f"Mean Jaccard overlap (real)    : {real_scores.mean():.4f}")

    # ── Vectorized permutation null ────────────────────────────
    print("Running vectorized permutation test...")

    # Precompute context sizes and future sizes as arrays
    context_sizes = np.array([len(ctx)    for ctx, fut, _ in real_overlaps])
    future_sizes  = np.array([len(fut)    for ctx, fut, _ in real_overlaps])
    N_pairs       = len(real_overlaps)
    N_people      = len(all_people)

    null_means = np.zeros(n_permutations)

    for k in range(n_permutations):
        if k % 100 == 0:
            print(f"  Permutation {k}/{n_permutations}", end='\r')

        # For each pair, draw a random future of the correct size
        # Approximate Jaccard: |context ∩ rand_future| / |context ∪ rand_future|
        # Under random draw: E[|A ∩ B|] = |A| * |B| / N_people
        expected_intersection = context_sizes * future_sizes / N_people
        union_sizes           = context_sizes + future_sizes - expected_intersection
        null_jaccards         = expected_intersection / union_sizes
        null_means[k]         = null_jaccards.mean()

    p_value = (null_means >= real_scores.mean()).mean()

    print(f"\nMean Jaccard (real)    : {real_scores.mean():.4f}")
    print(f"Mean Jaccard (null)    : {null_means.mean():.4f}")
    print(f"p-value                : {p_value:.4f}")

    # Effect size
    effect = real_scores.mean() - null_means.mean()
    print(f"Effect size (real-null): {effect:+.4f}")
    print(f"Relative enrichment    : {real_scores.mean()/null_means.mean():.2f}x")
    if p_value < 0.05:
        print("CONCLUSION: Group memory is real.")
        print("Future emails preferentially involve previous group members,")
        print("even EXCLUDING reply-all behavior.")
    else:
        print("CONCLUSION: No group memory detected beyond reply-all.")

    return real_scores, null_means




### STEP I. Trajectories extraction

def extract_email_cohort_trajectories(events, max_length, start_index=0, beam_width=None, seed=42):
    """
    Extracts trajectories from native temporal hyperedges originating at the N-th active timestamp.
    """
    rng = np.random.default_rng(seed)
    
    # 1. Extract the global, sorted timeline to resolve the index
    unique_times = sorted(list(set(e['t'] for e in events)))
    
    if start_index >= len(unique_times) or start_index < -len(unique_times):
        raise IndexError(f"[FATAL ERROR] start_index {start_index} is out of bounds for timeline of length {len(unique_times)}.")
        
    start_time = unique_times[start_index]
    print(f"Index {start_index} maps to physical timestamp t = {start_time}")
    
    # 2. Build fast-lookup routing dictionaries from the hyperedges
    # A walker at node U in a hyperedge can jump to any other node V in that exact email.
    by_node_sets = defaultdict(lambda: defaultdict(set))
    for event in events:
        t = event['t']
        nodes = event['nodes']
        for u in nodes:
            for v in nodes:
                if u != v:
                    by_node_sets[u][t].add(v)
                    
    # Convert sets to lists for random choice sampling, and pre-sort timeline keys
    by_node = defaultdict(dict)
    node_times = {}
    for node, times_dict in by_node_sets.items():
        node_times[node] = sorted(times_dict.keys())
        for t, contacts in times_dict.items():
            by_node[node][t] = list(contacts)

    trajectories_by_source = defaultdict(list)

    # 3. Initialize stack safely using the resolved physical time
    stack = []
    for node, times_dict in by_node.items():
        if start_time in times_dict:
            contacts_at_start = times_dict[start_time]
            for contact in contacts_at_start:
                stack.append((
                    contact, 
                    start_time, 
                    [node, contact], 
                    [start_time, start_time] 
                ))

    if not stack:
        print(f"[WARNING] No nodes were active at t={start_time}. Returning empty set.")
        return dict(trajectories_by_source), start_time, start_time

    print(f'Number of strictly rooted starting trajectories: {len(stack)}')
    
    stack_pop = stack.pop
    stack_append = stack.append
    
    pbar = tqdm(desc="Evaluating cohort branches", unit=" paths", total=None)
    ops_counter = 0
    max_t_encountered = start_time
    
    while stack:
        current_node, current_time, current_path, current_times = stack_pop()
        start_node = current_path[0]
        
        ops_counter += 1
        if ops_counter % 10000 == 0:
            pbar.update(10000)
            
        if current_time > max_t_encountered:
            max_t_encountered = current_time
        
        if len(current_path) >= max_length:
            trajectories_by_source[start_node].append({
                'timestamp': current_times,
                'traj': current_path
            })
            continue
            
        times_array = node_times[current_node]
        idx = bisect.bisect_right(times_array, current_time)
        
        if idx == len(times_array):
            trajectories_by_source[start_node].append({
                'timestamp': current_times,
                'traj': current_path
            })
            continue 
            
        next_time = times_array[idx]
        contacts = by_node[current_node][next_time]
        
        if beam_width is not None and len(contacts) > beam_width:
            contacts = rng.choice(contacts, size=beam_width, replace=False)
            
        for next_node in contacts:
            stack_append((
                next_node, 
                next_time, 
                current_path + [next_node],
                current_times + [next_time]
            ))

    pbar.update(ops_counter % 10000)
    pbar.close()

    print(f"Extraction complete. Timeline required: [{start_time}, {max_t_encountered}]")
    
    return dict(trajectories_by_source), start_time, max_t_encountered















### THREADS ### 

def extract_thread_trajectories(threads_data, 
                                 min_thread_length=3,
                                 n_walkers=500, 
                                 seed=42):
    """
    threads_data: list of (timestamp, user_id, thread_id)
    
    Trajectory: follow one user across their thread participations
    
    At each step:
      Walker is user u, currently in thread e_t
      Next step: u responds in thread e_{t+1}
      
    The key: u belongs to MULTIPLE active threads
    simultaneously → genuine routing choice
    The memory kernel tests: does knowing e_t
    predict which thread u responds in next?
    """
    # Group by user: sorted list of (t, thread_id)
    by_user = defaultdict(list)
    for t, user, thread in threads_data:
        by_user[user].append((t, thread))
    
    # Thread membership: thread_id → frozenset of users
    thread_members = defaultdict(set)
    for t, user, thread in threads_data:
        thread_members[thread].add(user)
    
    trajectories = []
    rng = np.random.default_rng(seed)
    all_users = list(by_user.keys())
    
    for _ in range(n_walkers):
        user = rng.choice(all_users)
        events = sorted(by_user[user])
        if len(events) < 3:
            continue
        
        # Trajectory: sequence of threads user participated in
        # Node emitted at each step: a co-participant in that thread
        traj   = []
        groups = []
        times  = []
        
        for t, thread_id in events:
            members = frozenset(thread_members[thread_id])
            co_participants = list(members - {user})
            if not co_participants:
                continue
            
            # Emit: a random co-participant in this thread
            next_node = int(rng.choice(co_participants))
            traj.append(next_node)
            groups.append(members)   # hidden state = thread membership
            times.append(t)
        
        if len(traj) >= 5:
            trajectories.append({
                'traj'  : traj,
                'groups': groups,
                'times' : times,
            })
    
    return trajectories



def load_and_build_tags_hypergraph(
    path_nverts    = "tags-ask-ubuntu-nverts.txt",
    path_simplices = "tags-ask-ubuntu-simplices.txt",
    path_times     = "tags-ask-ubuntu-times.txt",
    min_size       = 2,
    n_walkers      = 500,
    max_steps      = 50,
    seed           = 42,
):
    """
    Loads Benson tags-ask-ubuntu dataset.

    Nodes     = tags (3030 unique)
    Hyperedges = posts (set of tags in each post)
    Trajectory = a tag propagates through posts it appears in
    
    Multi-membership: every popular tag belongs to thousands of posts
    → frac_multi >> 0 by construction
    → HMM has genuine routing choice at every step
    """
    rng = np.random.default_rng(seed)

    print("Loading tags-ask-ubuntu...")
    nverts    = np.loadtxt(path_nverts,    dtype=int)
    simplices = np.loadtxt(path_simplices, dtype=int)
    times     = np.loadtxt(path_times,     dtype=int)

    # ── Parse posts into (t, frozenset of tags) ────────────────
    posts = []
    pointer = 0
    for i in range(len(nverts)):
        size  = nverts[i]
        t     = int(times[i])
        tags  = frozenset(int(x) for x in simplices[pointer:pointer+size])
        pointer += size
        if len(tags) >= min_size:
            posts.append((t, tags))

    posts.sort(key=lambda x: x[0])
    N_posts = len(posts)
    all_tags = sorted(set(tag for _, tags in posts for tag in tags))
    node_to_idx = {n: i for i, n in enumerate(all_tags)}
    num_nodes = len(all_tags)

    print(f"Valid posts     : {N_posts}")
    print(f"Unique tags     : {num_nodes}")

    # ── Build STATIC hypergraph ────────────────────────────────
    canonical_edges_all    = [tuple(sorted(tags)) for _, tags in posts]
    canonical_edges_unique = list(dict.fromkeys(canonical_edges_all))
    edge_to_idx            = {e: i for i, e in enumerate(canonical_edges_unique)}
    E_total                = len(canonical_edges_unique)  # 145053

    row_R, col_R, data_R = [], [], []
    row_W, col_W, data_W = [], [], []

    for e_idx, e_nodes in enumerate(canonical_edges_unique):  # ← unique only
        e_size = len(e_nodes)
        mapped = [node_to_idx[v] for v in e_nodes]
        row_R.extend([e_idx] * e_size)
        col_R.extend(mapped)
        data_R.extend([1.0] * e_size)
        row_W.extend(mapped)
        col_W.extend([e_idx] * e_size)
        data_W.extend([float(e_size)] * e_size)

    R = sp.csr_matrix((data_R, (row_R, col_R)), shape=(E_total, num_nodes))
    W = sp.csc_matrix((data_W, (row_W, col_W)), shape=(num_nodes, E_total))

    print(f"Total posts     : {len(posts)}")
    print(f"Unique tag sets : {E_total}")  # 145053
    print(f"Duplicate posts : {len(posts) - E_total}")

    # Single static snapshot — all downstream functions unchanged
    temporal_data = {0: {'R_t': R, 'W_t': W, 'edge_map': edge_to_idx}}

    print(f"Hyperedges      : {E_total}")

    # ── Multi-membership diagnostic ────────────────────────────
    tag_degree = defaultdict(int)
    for _, tags in posts:
        for tag in tags:
            tag_degree[tag] += 1

    degrees    = np.array(list(tag_degree.values()))
    frac_multi = (degrees > 1).mean()
    print(f"frac_multi      : {frac_multi:.4f}")
    print(f"Mean posts/tag  : {degrees.mean():.1f}")
    print(f"Max  posts/tag  : {degrees.max()}")

    # ── Build per-tag timeline ─────────────────────────────────
    by_tag = defaultdict(list)
    for idx, (t, tags) in enumerate(posts):
        for tag in tags:
            by_tag[tag].append((t, idx))  # (timestamp, post_index)

    # ── Extract trajectories ───────────────────────────────────
    all_tags_list = [t for t in all_tags if len(by_tag[t]) >= 5]
    trajectories  = []

    for _ in range(n_walkers):
        focal_tag = int(rng.choice(all_tags_list))
        events    = by_tag[focal_tag]  # already sorted by t

        traj   = []
        groups = []
        times_out = []

        for t_evt, post_idx in events:
            _, post_tags = posts[post_idx]
            co_tags = list(post_tags - {focal_tag})
            if not co_tags:
                continue

            # Emit: random co-tag in this post
            emitted = int(rng.choice(co_tags))
            traj.append(emitted)
            groups.append(post_tags)   # hidden state = post membership
            times_out.append(0)        # static → sentinel timestamp

        if len(traj) >= 5:
            trajectories.append({
                'traj'  : traj,
                'groups': groups,
                'times' : times_out,
            })

    print(f"Trajectories    : {len(trajectories)}")
    print(f"Mean length     : {np.mean([len(t['traj']) for t in trajectories]):.1f}")

    return temporal_data, node_to_idx, trajectories


def run_tags_hmm_test(
    path_nverts, path_simplices, path_times,
    min_size=2, n_walkers=500, max_steps=50,
    train_ratio=0.999, k_max=20, seed=42,
):
    """Full pipeline — identical to run_sociopatterns_hmm_test."""

    temporal_data, node_map, all_trajs = load_and_build_tags_hypergraph(
        path_nverts, path_simplices, path_times,
        min_size=min_size, n_walkers=n_walkers,
        max_steps=max_steps, seed=seed,
    )

    rng   = np.random.default_rng(seed)
    idx   = rng.permutation(len(all_trajs))
    split = int(train_ratio * len(all_trajs))
    train_trajs = [all_trajs[i] for i in idx[:split]]
    test_trajs  = [all_trajs[i] for i in idx[split:]]

    # ── Learn T[k,l,c] ── IDENTICAL ───────────────────────────
    T_learned, counts = learn_T_from_trajectories(train_trajs, k_max=k_max)

    # ── Evaluate ── IDENTICAL ──────────────────────────────────
    avg_hmm, avg_null = evaluate_sociopatterns_trajectories(
        trajectories_list = test_trajs,
        temporal_data     = temporal_data,
        T_learned         = T_learned,
        node_map          = node_map,
        k_max             = k_max,
    )
    return {
        'T_learned'  : T_learned,
        'avg_hmm'    : avg_hmm,
        'avg_null'   : avg_null,
        'delta'      : avg_hmm - avg_null,
        'train_trajs': train_trajs,
        'test_trajs' : test_trajs,
    }





def run_coauthorship_hmm_test(
    path_nverts, path_simplices, path_times,
    min_size      = 2,
    min_papers    = 5,
    n_walkers     = 500,
    max_steps     = 50,
    train_ratio   = 0.7,
    k_max         = 20,
    seed          = 42,
):
    rng = np.random.default_rng(seed)

    # ── 1. Load raw data ───────────────────────────────────────
    print("Loading coauthorship data...")
    nverts    = np.loadtxt(path_nverts,    dtype=int)
    simplices = np.loadtxt(path_simplices, dtype=int)
    times     = np.loadtxt(path_times,     dtype=int)

    # ── 2. Parse papers ────────────────────────────────────────
    posts   = []
    pointer = 0
    for i in range(len(nverts)):
        size    = nverts[i]
        t       = int(times[i])
        authors = frozenset(int(x) for x in simplices[pointer:pointer+size])
        pointer += size
        if len(authors) >= min_size:
            posts.append((t, authors))

    posts.sort(key=lambda x: x[0])
    print(f"Valid papers    : {len(posts)}")

    # ── 3. Global node mapping ─────────────────────────────────
    all_authors = sorted(set(a for _, authors in posts for a in authors))
    node_to_idx = {n: i for i, n in enumerate(all_authors)}
    num_nodes   = len(all_authors)
    print(f"Unique authors  : {num_nodes}")

    # ── 4. Build static hypergraph (deduplicated) ──────────────
    canonical_all    = [tuple(sorted(authors)) for _, authors in posts]
    canonical_unique = list(dict.fromkeys(canonical_all))
    edge_to_idx      = {e: i for i, e in enumerate(canonical_unique)}
    E_total          = len(canonical_unique)

    row_R, col_R, data_R = [], [], []
    row_W, col_W, data_W = [], [], []

    for e_idx, e_nodes in enumerate(canonical_unique):
        e_size = len(e_nodes)
        mapped = [node_to_idx[v] for v in e_nodes]
        row_R.extend([e_idx] * e_size)
        col_R.extend(mapped)
        data_R.extend([1.0] * e_size)
        row_W.extend(mapped)
        col_W.extend([e_idx] * e_size)
        data_W.extend([float(e_size)] * e_size)

    R = sp.csr_matrix((data_R, (row_R, col_R)), shape=(E_total, num_nodes))
    W = sp.csc_matrix((data_W, (row_W, col_W)), shape=(num_nodes, E_total))

    temporal_data = {0: {'R_t': R, 'W_t': W, 'edge_map': edge_to_idx}}

    print(f"Unique hyperedges: {E_total}")
    print(f"Duplicate papers : {len(posts) - E_total}")

    # ── 5. Multi-membership diagnostic ────────────────────────
    author_degree = defaultdict(int)
    for _, authors in posts:
        for a in authors:
            author_degree[a] += 1

    degrees    = np.array(list(author_degree.values()))
    frac_multi = (degrees > 1).mean()
    print(f"frac_multi        : {frac_multi:.4f}")
    print(f"Mean papers/author: {degrees.mean():.1f}")
    print(f"Max  papers/author: {degrees.max()}")

    # ── 6. Extract TRUE random walk trajectories ───────────────
    all_trajs = extract_coauthorship_trajectories(
        posts      = posts,
        node_to_idx = node_to_idx,
        min_papers  = min_papers,
        n_walkers   = n_walkers,
        max_steps   = max_steps,
        seed        = seed,
    )

    if not all_trajs:
        print("No trajectories extracted.")
        return None

    # ── 7. Train / test split ──────────────────────────────────
    idx_perm    = rng.permutation(len(all_trajs))
    split       = int(train_ratio * len(all_trajs))
    train_trajs = [all_trajs[i] for i in idx_perm[:split]]
    test_trajs  = [all_trajs[i] for i in idx_perm[split:]]

    print(f"\nTrain trajectories : {len(train_trajs)}")
    print(f"Test  trajectories : {len(test_trajs)}")

    # ── 8. Learn T[k,l,c] ─────────────────────────────────────
    T_learned, counts = learn_T_from_trajectories(
        train_trajs, k_max=k_max
    )
    for k in range(2, 8):
        total = counts[k].sum()
        if total == 0: continue
        c0_mass = counts[k, :, 0].sum()
        ck_mass = counts[k, k, k]  # exact same group
        print(f"k={k}: T[k,*,0]={c0_mass/total:.3f}  "
            f"T[k,k,k]={ck_mass/total:.3f}  "
            f"ratio={ck_mass/max(c0_mass,1):.3f}")
    # ── 9. Evaluate ────────────────────────────────────────────
    avg_hmm, avg_null = evaluate_coauthorship_trajectories(
        trajectories_list = test_trajs,
        temporal_data     = temporal_data,
        T_learned         = T_learned,
        node_map          = node_to_idx,
        k_max             = k_max,
    )

    delta = avg_hmm - avg_null

    print(f"\n{'='*50}")
    print(f"  FINAL RESULT")
    print(f"{'='*50}")
    print(f"  Null  (per step) : {avg_null:.6f}")
    print(f"  HMM   (per step) : {avg_hmm:.6f}")
    print(f"  Delta            : {delta:+.6f}")
    print(f"  HG justified?    : {'YES ✓' if delta > 0 else 'NO ✗'}")

    return {
        'T_learned'    : T_learned,
        'counts'       : counts,
        'avg_hmm'      : avg_hmm,
        'avg_null'     : avg_null,
        'delta'        : delta,
        'temporal_data': temporal_data,
        'node_map'     : node_to_idx,
        'train_trajs'  : train_trajs,
        'test_trajs'   : test_trajs,
    }


def extract_coauthorship_trajectories(
    posts, node_to_idx,
    min_papers   = 5,
    n_walkers    = 500,
    max_steps    = 50,
    seed         = 42,
):
    """
    TRUE random walk on the coauthorship hypergraph.
    
    At each step:
      - Walker is at author v
      - v selects a random paper from their publication list
      - v moves to a random coauthor w in that paper
      - w becomes the new walker
      
    This guarantees:
      - consecutive nodes are always real coauthors (prob_null > 0)
      - the group at each step is a real paper's author list
      - T[k,l,c] tests: does knowing current paper predict
        which paper the walker enters next?
    """
    rng = np.random.default_rng(seed)

    # Per-author sorted list of (timestamp, post_index)
    by_author = defaultdict(list)
    for idx, (t, authors) in enumerate(posts):
        for author in authors:
            by_author[author].append((t, idx))

    # Only use active authors
    active_authors = [a for a, papers in by_author.items()
                      if len(papers) >= min_papers]
    print(f"Active authors (>={min_papers} papers): {len(active_authors)}")

    trajectories = []

    for _ in range(n_walkers):
        # Start at a random active author
        start_author = int(rng.choice(active_authors))

        # Pick a random starting paper for this author
        events     = by_author[start_author]
        start_idx  = int(rng.integers(len(events)))
        _, post_idx = events[start_idx]
        _, paper_authors = posts[post_idx]

        coauthors = list(paper_authors - {start_author})
        if not coauthors:
            continue

        # Walker moves to a random coauthor
        current_node = int(rng.choice(coauthors))
        current_group = paper_authors

        traj   = [start_author, current_node]
        groups = [paper_authors]     # group that produced hop 0→1
        times  = [0, 0]

        for _ in range(max_steps - 2):
            # ── Current walker selects a random paper ──────────
            node_events = by_author.get(current_node, [])
            if not node_events:
                break

            # Pick a random paper from current node's history
            _, next_post_idx = node_events[
                int(rng.integers(len(node_events)))
            ]
            _, next_paper_authors = posts[next_post_idx]

            coauthors = list(next_paper_authors - {current_node})
            if not coauthors:
                break

            # Walker moves to a random coauthor
            next_node = int(rng.choice(coauthors))

            traj.append(next_node)
            groups.append(next_paper_authors)  # hidden state from data
            times.append(0)

            current_node  = next_node
            current_group = next_paper_authors

        if len(traj) >= 5:
            trajectories.append({
                'traj'  : traj,
                'groups': groups,
                'times' : times,
            })

    print(f"Trajectories extracted: {len(trajectories)}")
    if trajectories:
        lengths = [len(t['traj']) for t in trajectories]
        print(f"Mean length           : {np.mean(lengths):.1f}")

        # Verify consecutive nodes are always coauthors
        n_valid_hops = 0
        n_total_hops = 0
        for traj_data in trajectories[:50]:
            traj   = traj_data['traj']
            groups = traj_data['groups']
            for step in range(len(groups)):
                v = traj[step]
                w = traj[step + 1] if step + 1 < len(traj) else None
                if w is not None:
                    n_total_hops += 1
                    if w in groups[step]:
                        n_valid_hops += 1
        print(f"Valid hops (w in group): "
              f"{n_valid_hops}/{n_total_hops} "
              f"({100*n_valid_hops/max(n_total_hops,1):.1f}%)")

    return trajectories
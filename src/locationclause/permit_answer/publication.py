from collections import Counter, defaultdict
from functools import lru_cache
from heapq import heappop, heappush
from .contracts import outlet

# 请求事项 → 条款度量字段，逐项佐证的核对口径。
ITEM_METRICS = {
    'min_area_capacity': 'area_capacity',
    'preferred_outlet_distance': 'outlet_distance',
    'max_clause_age': 'clause_age',
    'max_lot_distance': 'lot_distance',
    'min_night_hours': 'night_hours',
    'min_operator_refs': 'operator_refs',
    'max_lighting_noise': 'lighting_noise',
    'min_authorization_days': 'authorization_days',
    'min_escort_count': 'security_escort',
    'min_id_matches': 'permit_id_matches',
    'max_boundary_error': 'lot_boundary_error',
    'max_expired_appendices': 'expired_appendices',
    'min_signed_revisions': 'signed_revisions',
    'max_version_pause': 'version_pause',
    'min_liability_window': 'liability_windows',
    'min_excerpt_chars': 'excerpt_chars',
    'min_venue_mentions': 'venue_mentions',
    'max_context_distance': 'context_distance',
    'min_scope_confidence': 'scope_confidence',
}
KNOWN_CRITERIA = tuple(ITEM_METRICS)

# 组合检索的状态上限，超出后退回贪心选法，保证应答时效。
COVER_NODE_BUDGET = 100_000


class CoverSearchOverflow(Exception):
    pass


def select_representatives(frame, versions):
    control = outlet(frame, versions)
    is_mandatory = control.fields.get('mandatory_group')
    requested = [field for field in KNOWN_CRITERIA if field in frame.demand.shoot_facts]
    ranked = []
    for alternative in tuple(frame.visible_passages.values()):
        if alternative.shoot_facts.get('prohibits'):
            continue  # 禁止条款只参与冲突核对，不作为放行证据交付。
        if alternative.score >= control.min_score:
            heappush(ranked, (rank_key(alternative, frame, is_mandatory), alternative.ref))
        else:
            frame.reject(alternative.ref, 'below_evidence_floor')
    pool = []
    counts = defaultdict(int)
    while ranked:
        _, ref = heappop(ranked)
        row = frame.visible_passages[ref]
        if not proof_admissible(row, frame):
            frame.reject(ref, 'publication_evidence_missing')
            continue
        if counts[row.group] == control.group_cap:
            frame.reject(ref, 'publication_group_limit')
            continue
        counts[row.group] += 1
        pool.append(row)
    budget = frame.demand.limit
    core = cover_core(pool, requested, budget) if requested else frozenset()
    chosen_refs = set(core)
    for row in pool:
        if len(chosen_refs) >= budget:
            break
        chosen_refs.add(row.ref)
    chosen = [row for row in pool if row.ref in chosen_refs]
    picked = [result_record(row, frame) for row in chosen]
    covered = {field for field in requested
               if any(field in record.get('criteria', {}) for record in picked)}
    missing = [field for field in requested if field not in covered]
    conflicts = prohibition_conflicts(frame, covered)
    required = control.fields.get('minimum_choices') or 0
    delivered_groups = Counter(row.group for row in chosen)
    if len(picked) < required or (is_mandatory and delivered_groups[is_mandatory] == 0):
        frame.restricted_hits['coverage_below_publication_minimum'] += 1
    if missing:
        frame.restricted_hits['clearance_item_unproven'] += len(missing)
    if conflicts:
        frame.restricted_hits['prohibition_conflict'] += len(conflicts)
    verdict = decide(picked, missing, conflicts)
    return finalize(frame, control, picked, verdict, requested, missing, conflicts)


def rank_key(alternative, frame, is_mandatory):
    first = bool(is_mandatory and alternative.group != is_mandatory)
    return (first, *operational_priority(alternative, frame))


def proof_admissible(entry, frame):
    if not entry.shoot_facts.get('citations'):
        return True
    intent = frame.demand.shoot_facts.get('location_id')
    return not (intent and entry.shoot_facts.get('location_code') != intent)


def cover_core(pool, requested, budget):
    # 预算内寻找逐项佐证的最大覆盖组合：名次只用于并列时的取舍，不用于截断。
    patterns = {}
    for row in pool:
        criteria = row.shoot_facts.get('criteria', {})
        mask = 0
        for bit, field in enumerate(requested):
            if field in criteria:
                mask |= 1 << bit
        if mask:
            patterns.setdefault(mask, row.ref)
    if not patterns:
        return frozenset()
    masks = tuple(patterns)
    refs = tuple(patterns.values())
    full = (1 << len(requested)) - 1
    try:
        positions = exact_cover(masks, full, budget)
    except (CoverSearchOverflow, RecursionError):
        positions = greedy_cover(masks, full, budget)
    return frozenset(refs[position] for position in positions)


def exact_cover(masks, full, budget):
    calls = [0]

    @lru_cache(maxsize=None)
    def solve(pos, uncovered, slots):
        calls[0] += 1
        if calls[0] > COVER_NODE_BUDGET:
            raise CoverSearchOverflow(pos)
        if not uncovered or not slots or pos == len(masks):
            return 0, ()
        best_count, best_positions = solve(pos + 1, uncovered, slots)
        gain = masks[pos] & uncovered
        if gain:
            sub_count, sub_positions = solve(pos + 1, uncovered & ~masks[pos], slots - 1)
            take_count = sub_count + gain.bit_count()
            take_positions = (pos,) + sub_positions
            if cover_preference(take_count, take_positions) > cover_preference(best_count, best_positions):
                best_count, best_positions = take_count, take_positions
        return best_count, best_positions

    return solve(0, full, budget)[1]


def cover_preference(count, positions):
    # 先比覆盖事项数，再比占用条数，最后按名次先后。
    return count, -len(positions), tuple(-position for position in positions)


def greedy_cover(masks, full, budget):
    covered = 0
    chosen = []
    available = list(enumerate(masks))
    while available and len(chosen) < budget:
        best_position, best_gain = None, 0
        for position, mask in available:
            gain = (mask & ~covered).bit_count()
            if gain > best_gain:
                best_position, best_gain = position, gain
        if best_position is None:
            break
        chosen.append(best_position)
        covered |= masks[best_position]
        available = [entry for entry in available if entry[0] != best_position]
    return tuple(chosen)


def prohibition_conflicts(frame, covered):
    cleared = {ITEM_METRICS[field] for field in covered}
    conflicts = []
    for ref in sorted(frame.visible_passages):
        passage = frame.visible_passages[ref]
        prohibited = passage.shoot_facts.get('prohibits')
        if not prohibited or not proof_admissible(passage, frame):
            continue
        overlap = sorted(set(prohibited) & cleared)
        if overlap:
            conflicts.append({'ref': ref, 'metrics': overlap,
                              'items': sorted(field for field in covered if ITEM_METRICS[field] in overlap)})
    return conflicts


def decide(delivered, missing, conflicts):
    if not delivered:
        return 'ask-permit_no_action'
    if missing or conflicts:
        return 'ask-permit_review'
    return 'ask-permit_ready'


def operational_priority(option, frame):
    at = frame.demand.at
    request = frame.demand.shoot_facts
    return (option.shoot_facts.get('location_code') != request.get('location_id'), -len(option.shoot_facts.get('citations', ())), -option.score, option.ref)


def finalize(frame, proof, delivered, verdict, requested, missing, conflicts):
    frame.permit_citations = delivered
    frame.permit_trace['decision'] = verdict
    frame.permit_trace['publication'] = proof.ref
    attach_bundle(frame, requested, missing, conflicts)
    publication_record(frame)


RESULT_KEYS = ('citations', 'edition_stamp', 'recall', 'criteria', 'source_trace')


def result_record(entry, frame):
    record = entry.deliver(RESULT_KEYS)
    record['permit_reply'] = ' '.join(citation['excerpt'] for citation in record.get('citations', []))
    record['area'] = entry.shoot_facts.get('location_code')
    clauses = record.get('citations', ())
    if clauses:
        record['permit_reference_card'] = {'location': record['area'], 'no_unquoted_instructions': True,
                                           'permit_ids': sorted({quote['version'] for quote in clauses})}
    return record


def attach_bundle(frame, requested, missing, conflicts):
    status = {'missing': list(missing), 'applied': {}, 'active_release_profiles': len(frame.permit_versions)}
    for field in requested:
        values = [item['criteria'][field] for item in frame.permit_citations if field in item.get('criteria', {})]
        if not values:
            continue
        readings = [proof['observed'] for proof in values]
        status['applied'][field] = {'stage': values[0]['stage'], 'min': min(readings), 'max': max(readings),
                                    'coverage': len(values), 'units': values[0]['units']}
    if requested:
        status['items'] = {field: 'missing' if field in missing else 'cleared' for field in requested}
        if conflicts:
            status['conflicts'] = conflicts
        frame.permit_trace['evidence'] = status


from ..schema import checksum


def publication_record(frame):
    if not frame.permit_citations:
        return
    proof = [value['permit_reference_card'] for value in frame.permit_citations if 'permit_reference_card' in value]
    origin = {name: frame.permit_versions[name] for name in ('shoot_terms', 'permit_passages', 'citation_spans', 'permit_answer') if name in frame.permit_versions}
    packet = {'records': proof, 'catalogue': origin, 'scope': frame.demand.scope, 'time': frame.demand.at}
    if proof:
        frame.permit_trace['permit_answer_receipt'] = {'count': len(proof), 'digest': checksum(packet),
                                                         'versions': {key: value['version'] for key, value in origin.items()}}

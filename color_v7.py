"""V7 pants-only color heuristic, identical to the offline experiment."""

def candidate_pants(detail):
    """Exploratory rule, not a calibrated intrinsic fabric-color classifier."""
    d = detail.get('color_diagnostics', {})
    groups = d.get('all_color_groups', [])
    if not groups or groups[0].get('name') != 'black':
        return False
    colors = {g['name']: g for g in groups}
    black, gray = colors.get('black', {}), colors.get('gray', {})
    if not black or not gray:
        return False
    b, g = black.get('rgb', []), gray.get('rgb', [])
    if len(b) != 3 or len(g) != 3:
        return False
    midtones = sum(c.get('share_percent', 0) for c in d.get('clusters_before_merging', [])
                   if c.get('name') == 'gray' and len(c.get('rgb', [])) == 3
                   and 55 <= sum(c['rgb'])/3 <= 105
                   and max(c['rgb']) - min(c['rgb']) <= 12)
    return (d.get('neutral_percent', 0) >= 95
            and black.get('share_percent', 0) + gray.get('share_percent', 0) >= 95
            and 50 <= black.get('share_percent', 0) <= 70
            and gray.get('share_percent', 0) >= 30
            and 25 <= sum(b)/3 <= 50 and max(b)-min(b) <= 8
            and 60 <= sum(g)/3 <= 100 and max(g)-min(g) <= 12
            and midtones >= 25)

def apply_pants_correction(garments, details):
    """Update classifier label only; preserve measured color shares and candidates."""
    detail = details.get('pants')
    if detail is None or str(garments.get('pants')).casefold() != 'black':
        return False
    if not candidate_pants(detail):
        return False
    garments['pants'] = 'gray'
    detail['classifier_color_decision'] = {
        'baseline': 'black', 'selected': 'gray',
        'rule': 'v7_charcoal_pants', 'manual_review_recommended': True,
    }
    return True

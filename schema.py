"""Stable feature contract; all values are literal strings."""
FEATURE_COLUMNS = ('gender', 'skin_color', 'hair_color', 'upper_clothes', 'pants', 'dress', 'skirt', 'hat', 'shoes')
SKIN_COLORS = ('White', 'Wheatish', 'Brown', 'Black', 'Unknown')
HAIR_COLORS = ('Black', 'Dark brown', 'Brown', 'Light brown', 'Blonde', 'Red / auburn', 'Gray', 'White', 'Unknown')
GARMENT_COLORS = ('Black', 'Gray', 'White', 'Red', 'Orange', 'Yellow', 'Green', 'Blue', 'Cyan / teal', 'Purple', 'Pink', 'Brown', 'Beige', 'None', 'Unknown')
VOCABULARY = {'gender': ('Male', 'Female', 'Unknown'), 'skin_color': SKIN_COLORS, 'hair_color': HAIR_COLORS, **{k: GARMENT_COLORS for k in FEATURE_COLUMNS[3:]}}

def canonical(value):
    if value is None or value.lower() in ('not detected', 'unknown'):
        return 'Unknown'
    return value[0].upper() + value[1:].lower()

def make_row(gender, skin, hair, garments):
    row = dict(zip(FEATURE_COLUMNS, (canonical(gender), canonical(skin), canonical(hair), *('None',)*6)))
    for key, value in garments.items():
        if key not in FEATURE_COLUMNS[3:]:
            raise ValueError(f'Unexpected garment: {key}')
        row[key] = canonical(value)
    for key, val in row.items():
        if val not in VOCABULARY[key]:
            raise ValueError(f'Unexpected category: {key}={val}')
    return row

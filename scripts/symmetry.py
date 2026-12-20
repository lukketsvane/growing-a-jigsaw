"""Apply a square symmetry to the quadrature underlying a training sheet."""


def indices(a, side, turn):
    """New flat indices for a collection of original pixels."""
    y, x = a // side, a % side
    if turn & 1:
        x = side - 1 - x
    if turn & 2:
        y = side - 1 - y
    if turn & 4:
        x, y = y, x
    return y * side + x


def measures(areas, side, turn):
    """The weights stay with their sites, however the units are stored."""
    if len(areas) == 5:
        ink, weights, owner, where, mass = areas
        head = (indices(ink, side, turn), weights)
    elif len(areas) == 4:
        ink, owner, where, mass = areas
        if ink.shape[-2:] != (side, side):
            raise ValueError("Dense masks must match the square score field")
        if turn & 1:
            ink = ink.flip(-1)
        if turn & 2:
            ink = ink.flip(-2)
        if turn & 4:
            ink = ink.transpose(-2, -1)
        head = (ink,)
    else:
        raise ValueError("Use the dense or sparse area cache")
    return (*head, owner, indices(where, side, turn), mass)

"""Recipe registry. A recipe is a function (rng, **params) -> Mesh | (Mesh, collider)."""
REGISTRY = []


def asset(id, kit, tags, variants, name=None):
    """variants: list of dicts; each may set 'seed', 'suffix' and recipe params."""
    def deco(fn):
        REGISTRY.append({"id": id, "kit": kit, "tags": tags, "name": name or id.replace("_", " ").title(),
                         "fn": fn, "variants": variants})
        return fn
    return deco


def lerp(a, b, t):
    return a + (b - a) * t

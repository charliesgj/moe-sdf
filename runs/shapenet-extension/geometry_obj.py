"""Read ShapeNet's triangulated two-sided rendering geometry as an unoriented surface set."""
from pathlib import Path


def geometry_obj(source: Path, destination: Path):
    """Keep original coordinates and the first winding of each reverse-wound face pair."""
    index_by_position = {}
    positions, remap = [], []
    first_windings, paired, faces = {}, set(), []
    raw_faces = 0
    for line in source.read_text().splitlines():
        fields = line.partition("#")[0].split()
        if not fields:
            continue
        if fields[0] == "v":
            xyz = tuple(float(v) for v in fields[1:4])
            if len(xyz) != 3:
                raise ValueError("Incomplete OBJ vertex")
            if xyz not in index_by_position:
                index_by_position[xyz] = len(positions) + 1
                positions.append("v " + " ".join(fields[1:4]))
            remap.append(index_by_position[xyz])
        elif fields[0] == "f":
            raw_faces += 1
            ids = [int(token.split("/", 1)[0]) for token in fields[1:]]
            if len(ids) != 3 or any(i == 0 or abs(i) > len(remap) for i in ids):
                raise ValueError("Expected a triangle with three valid OBJ position indices")
            face = tuple(remap[i - 1 if i > 0 else i] for i in ids)
            if len(set(face)) != 3:
                raise ValueError("Triangle has repeated positions")
            start = face.index(min(face))
            winding = face[start:] + face[:start]
            key = tuple(sorted(face))
            if key in first_windings:
                if key in paired or first_windings[key] != (winding[0], winding[2], winding[1]):
                    raise ValueError("Duplicate triangle is not a single opposite-winding pair")
                paired.add(key)
            else:
                first_windings[key] = winding
                faces.append("f %d %d %d" % face)
    destination.write_text("\n".join(positions + faces) + "\n")
    return {"source_positions": len(remap), "unique_positions": len(positions), "source_faces": raw_faces,
            "unique_faces": len(faces), "opposite_winding_pairs": len(paired)}

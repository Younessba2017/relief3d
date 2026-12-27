from pathlib import Path, PurePosixPath
import zipfile
import numpy as np
import csv


def sample_off(raw, rng, count=1024):
    """Échantillonner une surface OFF par aire, puis normaliser dans la boule unité."""
    lines = (line.split(b'#')[0].strip() for line in raw.splitlines())
    lines = (line for line in lines if line)
    header = next(lines)
    if not header.startswith(b'OFF'):
        raise ValueError("En-tête OFF absent")
    nv, nf = map(int, (header[3:].strip() or next(lines)).split()[:2])
    vertices = np.array([next(lines).split()[:3] for _ in range(nv)], dtype=np.float64)
    triangles = []
    for _ in range(nf):
        f = next(lines).split()
        size = int(f[0])
        if size < 3:
            continue
        ids = list(map(int, f[1:1+size]))
        if len(ids) != size or min(ids) < 0 or max(ids) >= nv:
            raise ValueError("Indices de face incorrects")
        for j in range(1, size-1):
            triangles.append((ids[0], ids[j], ids[j+1]))
    if not triangles:
        raise ValueError("Objet sans faces")
    tri = vertices[np.asarray(triangles)]
    area = np.linalg.norm(np.cross(tri[:,1]-tri[:,0], tri[:,2]-tri[:,0]), axis=1)
    if not np.isfinite(area.sum()) or area.sum() <= 0:
        raise ValueError("Surface invalide")
    picked = tri[rng.choice(len(tri), count, p=area/area.sum())]
    t = np.sqrt(rng.random((count,1)))
    v = rng.random((count,1))
    xyz = (1-t)*picked[:,0] + t*(1-v)*picked[:,1] + t*v*picked[:,2]
    xyz -= xyz.mean(axis=0)
    radius = np.linalg.norm(xyz, axis=1).max()
    if radius <= 0 or not np.isfinite(radius):
        raise ValueError("Nuage dégénéré")
    return (xyz/radius).astype('float32')


def prepare(archive, output, full=False, seed=42):
    output = Path(output)
    output.mkdir(exist_ok=True, parents=True)
    chooser, sampler = np.random.default_rng(seed), np.random.default_rng(seed+1)
    classes = ['chair', 'sofa']
    counts = (225, 25, 50) if full else (2, 1, 1)
    clouds, rows, seen = [], [], set()
    with zipfile.ZipFile(archive) as z:
        files = [f for f in z.namelist() if f.lower().endswith('.off')
                 and '__MACOSX' not in f and not PurePosixPath(f).name.startswith('.')]
        for label, cls in enumerate(classes):
            for original in ('train', 'test'):
                pool = sorted(f for f in files if PurePosixPath(f).parts[-3:-1] == (cls, original))
                chooser.shuffle(pool)
                wanted = counts[2] if original == 'test' else sum(counts[:2])
                if len(pool) < wanted:
                    raise ValueError(f"{cls}/{original} : {len(pool)} fichiers, besoin de {wanted}. Vérifier le ZIP.")
                for i, f in enumerate(pool[:wanted]):
                    key = (cls, PurePosixPath(f).name)
                    if key in seen:
                        raise ValueError(f"Doublon : {f}")
                    seen.add(key)
                    split = 'val' if original == 'train' and i >= counts[0] else original
                    try:
                        points = sample_off(z.read(f), sampler)
                    except Exception as exc:
                        raise ValueError(f"Vérifier le maillage {f}") from exc
                    rows.append((len(rows), f, cls, label, split))
                    clouds.append(points)
                print(cls, original, wanted)
    X = np.stack(clouds)
    y = np.array([r[3] for r in rows])
    split = np.array([r[4] for r in rows])
    assert X.shape == (2*sum(counts), 1024, 3) and np.isfinite(X).all()
    assert np.linalg.norm(X, axis=2).max() < 1.0001
    prefix = 'modelnet600' if full else 'pilote8'
    np.savez_compressed(output / (prefix+'.npz'), X=X, y=y, split=split)
    with (output / (prefix+'.csv')).open('w', encoding='utf8', newline='') as out:
        writer = csv.writer(out)
        writer.writerow(['index','file','class','label','split'])
        writer.writerows(rows)
    print('Dimensions', X.shape, 'Partitions', dict(zip(*np.unique(split, return_counts=True))))
    return X, y, split

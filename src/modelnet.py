from pathlib import Path, PurePosixPath
import zipfile
import numpy as np
import csv
import io


def normaliser(xyz):
    xyz = np.array(xyz, dtype=np.float64, copy=True)
    if xyz.ndim != 2 or xyz.shape[1] != 3 or not np.isfinite(xyz).all():
        raise ValueError("Coordonnées XYZ incorrectes")
    xyz -= xyz.mean(axis=0)
    radius = np.linalg.norm(xyz, axis=1).max()
    if radius <= 0 or not np.isfinite(radius):
        raise ValueError("Nuage dégénéré")
    return (xyz/radius).astype('float32')


def lire_ply(raw, rng, count=1024):
    """Lire les sommets XYZ de PLY ASCII ou binaires, sans charger les faces."""
    f = io.BytesIO(raw)
    if f.readline().strip() != b'ply':
        raise ValueError('En-tête PLY absent')
    types = dict(char='i1', uchar='u1', short='i2', ushort='u2', int='i4', uint='u4',
                 float='f4', double='f8', int8='i1', uint8='u1', int16='i2', uint16='u2',
                 int32='i4', uint32='u4', float32='f4', float64='f8')
    fmt, element, n, fields = None, None, None, []
    for line in f:
        row = line.decode('ascii').split()
        if not row or row[0] in ('comment','obj_info'):
            continue
        if row[0] == 'format':
            fmt = row[1]
        elif row[0] == 'element':
            element = row[1]
            if n is None and element != 'vertex':
                raise ValueError('Le premier élément PLY doit être vertex')
            if element == 'vertex':
                n = int(row[2])
        elif row[0] == 'property' and element == 'vertex':
            fields.append((row[2], types[row[1]]))
        elif row[0] == 'end_header':
            break
    names = [name for name,_ in fields]
    if n is None or not count <= n <= 2_000_000 or not set('xyz').issubset(names):
        raise ValueError('Nombre de sommets ou propriétés du PLY incorrects')
    if fmt == 'ascii':
        xyz = np.loadtxt(f, max_rows=n, usecols=tuple(names.index(c) for c in 'xyz'))
    else:
        order = {'binary_little_endian':'<','binary_big_endian':'>'}[fmt]
        dtype = np.dtype([(name,order+code) for name,code in fields])
        v = np.frombuffer(raw, dtype=dtype, count=n, offset=f.tell())
        xyz = np.column_stack([v[c] for c in 'xyz'])
    if len(xyz) != n:
        raise ValueError('Fichier PLY incomplet')
    if n > count:
        xyz = xyz[rng.choice(n,count,replace=False)]
    return normaliser(xyz)


def lire_obj(raw, rng):
    vertices, faces = [], []
    for line in raw.splitlines():
        row = line.partition(b'#')[0].split()
        if not row:
            continue
        if row[0] == b'v':
            vertices.append(b' '.join(row[1:4]))
        elif row[0] == b'f':
            indices = [int(item.split(b'/')[0]) for item in row[1:]]
            if 0 in indices:
                raise ValueError('Indice OBJ nul')
            ids = [i-1 if i>0 else len(vertices)+i for i in indices]
            faces.append((' '.join(map(str,[len(ids),*ids]))).encode())
    header = f'OFF\n{len(vertices)} {len(faces)} 0'.encode()
    return sample_off(b'\n'.join([header,*vertices,*faces]),rng)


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
    return normaliser(xyz)


def prepare(archive, output, full=False, seed=42):
    output = Path(output)
    output.mkdir(exist_ok=True, parents=True)
    chooser, sampler = np.random.default_rng(seed), np.random.default_rng(seed+1)
    classes = ['chair', 'sofa']
    counts = (225, 25, 50) if full else (2, 1, 1)
    clouds, rows, seen = [], [], set()
    with zipfile.ZipFile(archive) as z:
        readers = {'.ply':lire_ply,'.off':sample_off,'.obj':lire_obj}
        index = {}
        for f in z.namelist():
            path = PurePosixPath(f.replace(chr(92),'/').lower())
            if path.suffix not in readers or '__macosx' in path.parts or path.name.startswith('.'):
                continue
            parts = path.parts[:-1]
            for cls,part in zip(parts,parts[1:]):
                if cls in classes and part in ('train','test'):
                    index.setdefault((cls,part,path.suffix),[]).append(f)
                    break
        suffix = next((ext for ext in readers if all(
            len(index.get((c,s,ext),[])) >= need for c in classes
            for s,need in [('train',sum(counts[:2])),('test',counts[2])])),None)
        if not suffix:
            raise ValueError(f'Archive insuffisante. Effectifs disponibles : {[(k,len(v)) for k,v in index.items()]}')
        print('Format sélectionné',suffix)
        for label, cls in enumerate(classes):
            for original in ('train', 'test'):
                pool = sorted(index[(cls,original,suffix)])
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
                        points = readers[suffix](z.read(f), sampler)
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

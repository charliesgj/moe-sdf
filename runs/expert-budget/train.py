"""Train the preregistered 63 cells. Run from the repository root."""
import argparse
import csv
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, value):
    with tempfile.NamedTemporaryFile(mode='w', dir=path.parent, delete=False) as handle:
        json.dump(value, handle, indent=2, allow_nan=False)
        handle.write('\n')
    Path(handle.name).replace(path)


def matrix(plan):
    for obj in plan['objects']:
        for seed in plan['seeds']:
            yield obj, seed, 'mlp', 0
            for k in plan['budgets']:
                for sampler in plan['samplers']:
                    yield obj, seed, sampler, k


def train(plan, work, job):
    obj, seed, sampler, k = job
    name = f'{obj}-{seed}-{sampler}-{k}'
    folder = work / name
    folder.mkdir(exist_ok=True)
    checkpoint = folder / 'checkpoint.pt'
    entry = folder / 'selected.json'
    cmd = ['-m','sdf_project.train','--data',plan['objects'][obj]['data'],
           '--out',str(folder),'--seed',str(seed),'--steps',str(plan['steps']),
           '--device','cpu','--threads','1','--distance-loss',plan['distance_loss'],
           '--validation-every','100','--log-every','2000','--batch-size','256','--grad-batch-size','64']
    if k:
        cmd += ['--model','attention','--attention-mode','learned','--width','32','--depth','2','--experts',str(k),'--anchors',sampler]
    else:
        cmd += ['--model','baseline','--width','99','--depth','3']
    if entry.exists():
        record = read(entry)
        if record['sha256'] != digest(checkpoint) or record['command'] != cmd:
            raise ValueError(f'Changed completed cell {name}')
        return record
    if not checkpoint.exists():
        print('Training',name,flush=True)
        with (folder / 'stdout.log').open('a') as log:
            subprocess.run([sys.executable,*cmd],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
    config = read(folder / 'config.json')
    summary = read(folder / 'training_summary.json')
    expected = dict(seed=seed, steps=plan['steps'], distance_loss=plan['distance_loss'],
                    samples_sha256=plan['objects'][obj]['samples_sha256'], model='attention' if k else 'baseline')
    if k:
        expected.update(experts=k,anchors=sampler,attention_mode='learned')
    assert all(config[key] == val for key,val in expected.items())
    with (folder/'history.csv').open() as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows)==plan['steps']
    best = min((float(r['validation_sdf_mse']),int(r['step'])) for r in rows if r['validation_sdf_mse'])
    assert summary['selected_step']==best[1]
    record = dict(object=obj,seed=seed,sampler=sampler,k=k,path=f'{name}/checkpoint.pt',
                  sha256=digest(checkpoint), selected_step=best[1],validation_mse=best[0],command=cmd,
                  seconds=summary['seconds'],parameters=read(folder/'environment.json')['trainable_parameters'])
    save(entry,record)
    print('Finished',name,flush=True)
    return record


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work',type=Path,required=True)
    parser.add_argument('--workers',type=int,default=1)
    args=parser.parse_args()
    work=args.work.resolve()
    work.mkdir(parents=True,exist_ok=True)
    plan=read(HERE/'plan.json')
    for obj in plan['objects'].values():
        for name in ['mesh','samples']:
            assert digest(ROOT/obj['data']/f'{name}.npz') == obj[f'{name}_sha256']
    identity={str(p.relative_to(ROOT)):digest(p) for p in [HERE/'plan.json',HERE/'train.py',*sorted((ROOT/'sdf_project').glob('*.py'))]}
    identity_path=work/'training-identity.json'
    if identity_path.exists() and identity != read(identity_path):
        raise ValueError('Source or plan changed; use a fresh work directory')
    save(identity_path,identity)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        rows=list(pool.map(lambda job:train(plan,work,job),matrix(plan)))
    save(work/'selected.json',rows)


if __name__=='__main__':
    main()

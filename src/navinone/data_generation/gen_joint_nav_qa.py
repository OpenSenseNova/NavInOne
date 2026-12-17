# Adapted for NavInOne from the MIT-licensed SenseNova-Nav training project.
"""Generate training QA from trajectories and NavInOne-Spatial annotations."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import tempfile

from PIL import Image
from navinone.data_generation import multion_adapter as adapter
from navinone.data_generation.layout import (
    LHPR_ADDED_SHARDS, lhpr_added_source, qa_path, scene_dataset, trajectory_dir,
)
from navinone.data_generation.gen_agentic_nav_qa import process_single_trajectory
from navinone.data_generation.gen_agentic_region_detection_qa import process_single_trajectory_region
from navinone.data_generation.gen_agentic_subtask_judge_qa import process_single_scene
from navinone.data_generation.gen_agentic_subtask_split_qa import build_plan_prompt, clean_atomic_subtask_text
from navinone.data_generation.gen_multion_qa import panorama_entries
from navinone.data_generation.utils import AGENTIC_SYSTEM_PROMPT, DATA_DIR, build_vlnce_spatial_memory, lhvln_scene_split, make_qa_entry

from navinone.paths import configure_caches, work_dir

INPUTS = DATA_DIR
PANORAMAS = INPUTS / "panoramas"
KINDS = ('nav', 'subtask_split', 'region_detection', 'subtask_judge')
EXPECTED = {'multion_original':5020, 'multion_extension':4988,
            'lhvln_original':411, 'lhvln_scaling':5000, 'lhvln_extension':4558}
ROOTS = {group: trajectory_dir(INPUTS / "trajectories", group) for group in EXPECTED}
BUNDLE = Path("data/navinone_spatial")
SCENES = BUNDLE / "tasks/train_scenes.json"
REGIONS = BUNDLE / "region_topology"
OLD_ASSETS = INPUTS / 'multion_qa_assets'


def resolve_archived_path(root, path):
    path = Path(path)
    if not path.is_absolute():
        return path if path.is_relative_to(root) else root / path
    return root / path.relative_to(root.resolve())


def read(path):
    return json.loads(Path(path).read_text())


def file_record(path):
    path = Path(path)
    st = path.stat()
    return {'path':str(path), 'sha256':adapter.file_hash(path), 'bytes':st.st_size, 'mtime_ns':st.st_mtime_ns}


def verify(record):
    p = Path(record['path'])
    st = p.stat()
    if st.st_size != record['bytes'] or st.st_mtime_ns != record['mtime_ns'] or adapter.file_hash(p) != record['sha256']:
        raise ValueError(f'Source changed: {p}')


def benchmark(group):
    return 'MULTION' if group.startswith('multion') else 'LHPR-VLN'


def set_generation_root(root):
    global ROOTS, PANORAMAS, OLD_ASSETS
    trajectories = root / "trajectories"
    ROOTS = {}
    for group in EXPECTED:
        current = trajectory_dir(trajectories, group)
        legacy = trajectories / group
        ROOTS[group] = legacy if not current.is_dir() and legacy.is_dir() else current
    PANORAMAS = root / "panoramas"
    OLD_ASSETS = root / "multion_qa_assets"


def archived_multion_manifest():
    legacy = OLD_ASSETS.parent / "trajectories/multion_original"
    manifest = OLD_ASSETS / "manifest.json"
    if ROOTS["multion_original"] == legacy and manifest.is_file():
        return manifest
    return None


def prepare(generation_root, subset):
    set_generation_root(generation_root)
    manifest = read(SCENES)
    excluded = set(manifest['test_excluded_hashes'])
    scene_records = {s['scene']:s for s in manifest['scenes']}
    groups, skipped, sources = {}, 0, [file_record(SCENES)]
    for group, root in ROOTS.items():
        if not root.is_dir():
            if subset:
                continue
            raise FileNotFoundError(root)
        index = root/'trajectory_index.jsonl'
        indexed = [json.loads(l) for l in index.read_text().splitlines()] if index.exists() else None
        if indexed is not None:
            sources.append(file_record(index))
            destinations = [resolve_archived_path(root, r['destination']) for r in indexed]
            if len(set(destinations)) != len(destinations):
                raise ValueError('Duplicate index destinations')
            paths = [p/('trajectory.json' if group.startswith('multion') else 'task.json') for p in destinations]
        else:
            paths = sorted(root.glob('*/task_*/success/trial_*/task.json'))
        combined_lhpr = group in LHPR_ADDED_SHARDS and root == trajectory_dir(generation_root / "trajectories", group)
        rows = []
        for i, path in enumerate(paths):
            if not path.is_relative_to(root):
                raise ValueError(f'Index outside selected source: {path}')
            meta = read(path)
            if combined_lhpr and lhpr_added_source(meta["Episode"]) != group:
                continue
            record = file_record(path)
            if indexed is not None:
                row = indexed[i]
                if row['state'] not in ('complete','reused_complete') or record['sha256'] != row['trajectory_sha256']:
                    raise ValueError(f'Index metadata mismatch: {path}')
                scene = row['identity'][1]
                if row['identity'][0].rsplit('_',1)[1] != 'train' or row['identity'][3] != 'region_dfs':
                    raise ValueError(f'Unexpected split/planner: {row}')
            else:
                scene = meta['Scene']
                split = lhvln_scene_split(meta)[1]
                if split != 'train':
                    skipped += 1
                    continue
            scene_hash = scene.split('-',1)[1] if scene[:5].isdigit() else scene
            if scene_hash in excluded:
                raise ValueError(f'Benchmark test scene cannot enter training: {scene}')
            if scene not in scene_records:
                raise ValueError(f'Unknown training scene: {scene}')
            if group.endswith('extension') and not scene_records[scene]['eligible']['multion' if group.startswith('multion') else 'lhpr']:
                raise ValueError(f'Unapproved extension scene: {scene}')
            item = {'group':group,'scene':scene,'metadata':record,'directory':str(path.parent)}
            if indexed is not None:
                item['index_row'] = {**indexed[i], 'destination': str(path.parent)}
            if group.startswith('lhvln'):
                if meta['Scene'] != scene or lhvln_scene_split(meta)[1] != 'train':
                    raise ValueError(f'LH split/scene disagrees: {path}')
                item['memory'] = file_record(path.parent/'spatial_memory.json')
            rows.append(item)
        if not subset and len(rows) != EXPECTED[group]:
            raise ValueError(f'{group}: expected {EXPECTED[group]}, got {len(rows)}')
        if rows:
            groups[group] = rows
        print(group,len(rows),len({r['scene'] for r in rows}),flush=True)
    if not groups:
        raise ValueError("No training trajectories were found")
    old_manifest = archived_multion_manifest()
    old_assets = {"panoramas": {}}
    if old_manifest is not None:
        old_assets = read(old_manifest)
        if not old_assets['passed'] or old_assets['trajectory_index_sha256'] != adapter.file_hash(ROOTS['multion_original']/'trajectory_index.jsonl'):
            raise ValueError('Original MultiON QA assets/index mismatch')
        sources.append(file_record(old_manifest))
    jobs = []
    for group, rows in groups.items():
        grouped = defaultdict(list)
        for row in rows:
            grouped[row['scene']].append(row)
        for scene, items in sorted(grouped.items()):
            jobs.append({'key':group+'__'+scene,'group':group,'scene':scene,'rows':items})
    # Same-region QA is scene based: include each scene once per benchmark.
    for bench in ('MULTION','LHPR-VLN'):
        scenes = sorted({r['scene'] for g, rs in groups.items() if benchmark(g)==bench for r in rs})
        for scene in scenes:
            if bench=='MULTION' and scene in old_assets['panoramas']:
                origin = 'original_multion'
            else:
                dataset = scene_dataset(scene)
                root = PANORAMAS / dataset / scene
                if dataset == "mp3d" and not root.is_dir():
                    legacy = PANORAMAS / "other" / scene
                    if legacy.is_dir():
                        root = legacy
                if not root.is_dir():
                    if subset:
                        continue
                    raise FileNotFoundError(root)
                origin = str(root)
            jobs.append({'key':bench+'__panorama__'+scene,'group':bench.lower()+'_panoramas',
                         'scene':scene,'benchmark':bench,'panorama':origin})
    print('Prepared', len(jobs), 'jobs; excluded', skipped, 'original validation/test trajectories', flush=True)
    return jobs, sources, {group: len(rows) for group, rows in groups.items()}


def normalize_media(row):
    for key in ("image", "future_image", "source_trajectory"):
        items = row.get(key)
        if not items:
            continue
        scalar = isinstance(items, str)
        normalized = []
        for raw in ([items] if scalar else items):
            p = Path(raw)
            if p.is_absolute():
                candidates = (*ROOTS.values(), PANORAMAS / "hm3d", PANORAMAS / "mp3d", PANORAMAS / "other", OLD_ASSETS)
                root = next((r for r in candidates if p.is_relative_to(r.resolve())), None)
                if root is None:
                    raise ValueError(f"Media is outside the configured input roots: {raw}")
                p = root / p.relative_to(root.resolve())
            normalized.append(str(p))
        row[key] = normalized[0] if scalar else normalized


def validate_entry(row):
    normalize_media(row)
    turns = row['conversations']
    images = row.get('image',[])
    if sum(t['value'].count('<image>') for t in turns) != len(images):
        raise ValueError('Image placeholder count differs')
    if not turns or turns[-1]['from'] != 'gpt' or not turns[-1]['value'].strip():
        raise ValueError('Missing answer')
    allowed = tuple(str(p)+'/' for p in ROOTS.values()) + (str(PANORAMAS)+'/',str(OLD_ASSETS)+'/')
    for p in images+row.get('future_image',[]):
        if not str(Path(p)).startswith(allowed) or '..' in Path(p).parts:
            raise ValueError(f'Image outside selected sources/assets: {p}')


def finalize_part(folder, job, files):
    info = {}
    for kind, path in files.items():
        path = Path(path)
        target = folder/(kind+'.jsonl')
        count, h = 0, hashlib.sha256()
        with path.open() as src, target.open('wb') as out:
            for line in src:
                row = json.loads(line)
                validate_entry(row)
                row.update(source_dataset=job['group'], split='train')
                data = (json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n').encode()
                out.write(data);h.update(data);count+=1
        info[kind] = {'path':str(target), 'count':count, 'sha256':h.hexdigest()}
    return info


def lh_job(job, folder, local):
    files = {}
    for kind in KINDS:
        (local/kind).mkdir()
        files[kind] = local/kind/'train_0.jsonl'
        files[kind].touch()
    tasks = []
    for row in job['rows']:
        verify(row['metadata']);verify(row['memory'])
        directory = row['directory']
        task = read(row['metadata']['path'])
        # Validate all referenced RGB filenames without decoding terabytes again.
        frames = sorted(p for p in Path(directory).iterdir() if p.is_dir() and p.name.split('_',1)[0].lstrip('-').isdigit())
        for frame in frames:
            names = {p.name for p in frame.iterdir()}
            if not all(v+'.jpg' in names for v in ('left','front','right')):
                raise FileNotFoundError(f'Incomplete LH RGB triplet: {frame}')
        for frame in (frames[0],frames[len(frames)//2],frames[-1]):
            for view in ('left','front','right'):
                with Image.open(frame/(view+'.jpg')) as image:
                    image.load()
                    if image.size!=(512,512): raise ValueError('Unexpected image size')
        a, _ = process_single_trajectory((directory,'internvl',20,5,True,str(local/'nav'),0,True,True,'lhvln','jpg'))
        b, _ = process_single_trajectory_region((directory,'internvl',10,5,False,str(local/'region_detection'),0,True,'lhvln','jpg'))
        if a!='train' or b!='train': raise ValueError('Unexpected LH split')
        entry = make_qa_entry('internvl',build_plan_prompt(task['Fixed task instruction']),
            ', '.join(clean_atomic_subtask_text(s) for s in task['Subtask instruction']),
            extra={'scene_id':task['Scene'],'source_trajectory':directory},system_prompt=AGENTIC_SYSTEM_PROMPT)
        with files['subtask_split'].open('a') as out: out.write(json.dumps(entry,ensure_ascii=False)+'\n')
        tasks.append((task,directory))
    result = process_single_scene((job['scene'],str(ROOTS[job['group']]),'internvl',10,3,5,2,False,True,1.,0,
                                  str(local/'subtask_judge'),42,'lhvln','jpg'),task_data=tasks,split_override='train')
    if result['val'] or result['test']: raise ValueError('Judge split leakage')
    return finalize_part(folder, job, files)


def multion_job(job, folder, local):
    original = job["group"] == "multion_original"
    manifest = archived_multion_manifest() if original else None
    assets = read(manifest) if manifest is not None else None
    files={k:local/(k+'.raw.jsonl') for k in KINDS}
    handles={k:p.open('w') for k,p in files.items()}
    filters = Counter()
    try:
        for item in job['rows']:
            verify(item['metadata'])
            row=item['index_row'];meta=adapter.load_trajectory(row)
            key = adapter.trajectory_key(row)
            generated = Path(item["directory"]) / "regions.json"
            if generated.is_file():
                side = generated
            elif assets is not None:
                side = OLD_ASSETS / "regions" / job["scene"] / (key + ".json")
                if adapter.file_hash(side) != assets["region_files"][key]["sha256"]:
                    raise ValueError("Original MultiON region sidecar changed")
            else:
                side = PANORAMAS.parent / "multion_extension_regions" / job["scene"] / (key + ".regions.json")
            data = read(side)
            if data["identity"] != row["identity"] or data["trajectory_sha256"] != row["trajectory_sha256"]:
                raise ValueError(f"Region sidecar does not match trajectory: {side}")
            regions = data["observations"]
            snapshots=build_vlnce_spatial_memory(regions)
            if not snapshots: raise ValueError('Missing MultiON spatial memory')
            for kind,entries in [('nav',adapter.nav_entries(meta,'internvl',snapshots)),('subtask_split',[adapter.split_entry(meta,'internvl')]),
                                 ('subtask_judge',adapter.judge_entries(meta,'internvl',42)),('region_detection',adapter.region_entries(meta,'internvl',regions,filters))]:
                for entry in entries:
                    handles[kind].write(json.dumps(entry, ensure_ascii=False) + '\n')
            for images in (meta['_images'][0],meta['_images'][len(meta['_images'])//2],meta['_images'][-1]):
                for path in images:
                    with Image.open(path) as image:
                        image.load()
                        if image.size!=(512,512): raise ValueError('Unexpected image size')
    finally:
        for h in handles.values(): h.close()
    return finalize_part(folder, job, files)


def panorama_job(job, folder, local):
    if job['panorama']=='original_multion':
        regions=read(OLD_ASSETS/'manifest.json')['panoramas'][job['scene']]
    else:
        regions=[]
        scene = job['scene']
        record = next((s for s in read(SCENES)['scenes'] if s['scene'] == scene), None)
        if record is None:
            raise ValueError(f"Scene {scene} is not in the training list {SCENES}")
        annotation = REGIONS / record['dataset'].lower() / scene / "region_segmentation.json"
        graph = read(annotation)['regions']
        for region in sorted(Path(job['panorama']).iterdir()):
            if not region.is_dir(): continue
            samples=[]; rid=None; name=None
            for sample in sorted(region.glob('sample_*')):
                meta=read(sample/'metadata.json');rid=int(meta['region_id']);name=meta['region_name']
                if meta['scene_id']!=job['scene'] or graph[str(rid)]['name']!=name or meta['panorama_yaws_deg']!=list(range(0,360,30)):
                    raise ValueError(f'Panorama annotation mismatch: {sample}')
                images=[str(sample/f'yaw_{yaw:03d}.png') for yaw in range(0,360,30)]
                samples.append({'images':images,'position':meta['position']})
            if samples: regions.append({'id':rid,'name':name,'samples':samples})
    for region in regions:
        for sample in region['samples']:
            for path in sample['images']:
                if not Path(path).is_file(): raise FileNotFoundError(path)
            for path in (sample['images'][0],sample['images'][6]):
                with Image.open(path) as image:
                    image.load()
                    if image.size!=(512,512): raise ValueError(f'Unexpected panorama image size: {path}')
        path=local/'same.raw.jsonl'
    entries=panorama_entries(job['scene'],regions,'train','internvl',42)
    with path.open('w') as out:
        for row in entries:
            row['data_format']='multion' if job['benchmark']=='MULTION' else 'lhvln'
            out.write(json.dumps(row,ensure_ascii=False)+'\n')
    return finalize_part(folder, job, {'same_region_judge': path})


def work(job, run):
    folder = run / 'parts' / job['key']
    folder.mkdir(parents=True)
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        if 'panorama' in job:
            files = panorama_job(job, folder, Path(tmp))
        elif job['group'].startswith('multion'):
            files = multion_job(job, folder, Path(tmp))
        else:
            files = lh_job(job, folder, Path(tmp))
    for row in job.get('rows', ()):
        verify(row['metadata'])
        if 'memory' in row:
            verify(row['memory'])
    return {'key': job['key'], 'group': job['group'], 'files': files}


def generate_parts(jobs, run, generation_root, workers):
    results, errors = [], []
    with ProcessPoolExecutor(max_workers=workers, initializer=set_generation_root,
                             initargs=(generation_root,)) as pool:
        futures = {pool.submit(work, job, run): job for job in jobs}
        for finished, future in enumerate(as_completed(futures), start=1):
            try:
                results.append(future.result())
            except Exception as exc:
                errors.append(f"{futures[future]['key']}: {exc}")
            print(f'QA jobs: {finished}/{len(jobs)} ({len(errors)} failed)', flush=True)
    if errors:
        raise RuntimeError('QA generation failed:\n' + '\n'.join(errors))
    return results


def merge_parts(run, results, counts):
    staging = run / 'dataset'
    staging.mkdir()
    by_group = defaultdict(list)
    for result in results:
        by_group[result['group']].append(result)
    merged_counts = {}
    for group, parts in sorted(by_group.items()):
        selected = sorted(parts, key=lambda part: part['key'])
        for kind in sorted({kind for part in selected for kind in part['files']}):
            dst = staging / qa_path(group, kind)
            dst.parent.mkdir(parents=True, exist_ok=True)
            count = 0
            with dst.open('wb') as out:
                for part in selected:
                    info = part['files'][kind]
                    subhash = hashlib.sha256()
                    lines = 0
                    with Path(info['path']).open('rb') as src:
                        for block in iter(lambda: src.read(8 * 1024 * 1024), b''):
                            out.write(block)
                            subhash.update(block)
                            lines += block.count(b'\n')
                    if subhash.hexdigest() != info['sha256'] or lines != info['count']:
                        raise ValueError(f'QA part hash/count mismatch: {info["path"]}')
                    count += lines
            merged_counts[group, kind] = count
    for group, count in counts.items():
        if merged_counts.get((group, 'subtask_split')) != count:
            raise ValueError(f'{group}: expected {count} subtask split rows')
    return staging


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('outputs/data/qa'))
    parser.add_argument('--workers', type=int, default=12)
    parser.add_argument('--generation-root', type=Path, default=INPUTS)
    parser.add_argument('--subset', action='store_true', help='Allow fewer trajectories for a small run')
    args = parser.parse_args()
    if args.workers < 1:
        parser.error('--workers must be positive')
    try:
        output = work_dir(args.output, create=False)
        generation_root = work_dir(args.generation_root, create=False)
    except ValueError as exc:
        parser.error(str(exc))
    if output.exists() or output.is_symlink():
        parser.error(f'Choose a fresh QA output directory: {output}')
    if output.resolve().is_relative_to(generation_root.resolve()):
        parser.error('Choose a QA output outside the input generation directory')

    configure_caches()
    jobs, sources, counts = prepare(generation_root, args.subset)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.qa-', dir=output.parent) as tmp:
        run = Path(tmp)
        results = generate_parts(jobs, run, generation_root, args.workers)
        staging = merge_parts(run, results, counts)
        for record in sources:
            verify(record)
        if output.exists() or output.is_symlink():
            raise FileExistsError(output)
        staging.rename(output)
    print(f'Generated QA under {output}', flush=True)


if __name__ == '__main__':
    main()

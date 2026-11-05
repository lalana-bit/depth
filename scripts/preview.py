"""Export viewable depth PNGs and a compact scene overview."""
import csv
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / '.deps'))
import h5py
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1] / 'data'


def main():
    with (ROOT / 'pairs.csv').open(encoding='utf-8-sig') as f:
        rows = list(csv.DictReader(f))
    scenes, panels = {}, []
    for row in rows:
        path = ROOT / row['depth']
        if path.suffix == '.h5':
            with h5py.File(path) as f:
                depth = f['dataset'][:].astype(np.float32)
            valid = np.isfinite(depth) & (depth > 0)
        else:
            raw = np.asarray(Image.open(path))
            depth = raw.astype(np.float32) * .01
            valid = (raw > 0) & (raw < 65535)
        lo, hi = np.percentile(depth[valid], [1, 99])
        t = np.clip((np.where(valid, depth, lo)-lo)/max(float(hi-lo), 1e-6), 0, 1)
        palette = np.array([[35,23,80], [35,125,170], [60,190,120], [250,230,45]])
        color = np.stack([np.interp(t, np.linspace(0,1,4), palette[:,c]) for c in range(3)], axis=-1).astype('uint8')
        color[~valid] = 0
        colored = Image.fromarray(color)
        target = ROOT / row['dataset'] / row['scene'] / 'preview' / f'{row["frame"]}.png'
        target.parent.mkdir(exist_ok=True)
        full = Image.new('RGB', (depth.shape[1], depth.shape[0]+30), 'white')
        full.paste(colored, (0,30))
        ImageDraw.Draw(full).text((8,8), f'Display only | near {lo:.2f} m -> far {hi:.2f} m | black: invalid', fill='black')
        full.save(target)
        key = row['dataset'], row['scene']
        if key in scenes:
            scenes[key]['pairs'] += 1
            continue
        scenes[key] = dict(dataset=row['dataset'], scene=row['scene'], pairs=1,
            rgb=row['rgb'], depth=row['depth'], preview=target.relative_to(ROOT).as_posix(),
            depth_definition=row['depth_definition'])
        panel = Image.new('RGB', (640,270), 'white')
        draw = ImageDraw.Draw(panel)
        draw.text((8,6), f'{row["dataset"]} / {row["scene"]}', fill='black')
        draw.text((8,23), f'RGB | absolute depth display ({lo:.2f}-{hi:.2f} m)', fill='black')
        for j, image in enumerate([Image.open(ROOT/row['rgb']).convert('RGB'), colored]):
            image.thumbnail((320,216))
            panel.paste(image, (j*320+(320-image.width)//2, 48+(216-image.height)//2))
        panels.append(panel)
    sheet = Image.new('RGB', (1280,270*((len(panels)+1)//2)), '#dddddd')
    for i, panel in enumerate(panels):
        sheet.paste(panel, ((i%2)*640, (i//2)*270))
    sheet.save(ROOT/'scenes.jpg', quality=94)
    with (ROOT/'scenes.csv').open('w', encoding='utf-8-sig', newline='') as f:
        writer=csv.DictWriter(f, fieldnames=list(next(iter(scenes.values())))); writer.writeheader(); writer.writerows(scenes.values())
    print(f'Created {len(rows)} previews and {len(scenes)} scene panels.')


if __name__ == '__main__':
    main()

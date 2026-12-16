#!/usr/bin/env python3
"""Figure of real confirmatory objects: catalogue, and the grasp each order returns, rendered in the simulation.

Nothing here is new data. For each object the script
  1. rebuilds the cell with the protocol's own code (tools/research/phase7/egad_prepare.py, build) from the EGAD
     training archive, and checks the model and cell SHA-256 against the second confirmation's built.json;
  2. plans it with the planner binary under the original order (M0) and under X (the frozen learned_order_x.json),
     exports the catalogue, and checks the number of candidates, the number examined and the returned grasp
     against the archived orders.json.gz;
  3. reads whether each returned grasp was robust (held under the v3 criterion in the six standard conditions,
     torsion 0.005 m) from the archived trials.json.gz;
  4. renders, with MuJoCo, (a) the part on the table with every catalogue candidate drawn as the segment between
     its two jaw contacts (gate passed or not), and (b, c) a frame of the nominal trial of each returned grasp at
     the end of the hold phase, built with the experiment's own scene (research_grasping.phase6.physics.scene)
     and control schedule (research_grasping.phase7.physics). Colours and lights are added for rendering only.

Objects: the second confirmation's viable objects whose returned grasp differs between M0 and X, the four with
the most candidates examined by M0 (a rule fixed here, before rendering).

  MUJOCO_GL=egl python tools/editorial/make_egad_figure.py --egad EGAD_DIR --binary target/release/axisforge \\
      --work /tmp/egadfig --out publication/intelligent_service_robotics/figures
"""
import argparse
import gzip
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
R2 = ROOT/'research/phase7_extension/results/confirmation_x'
FROZEN_X = ROOT/'research/phase7_extension/frozen/learned_order_x.json'
STANDARD = ('nominal', 'mass x2', 'mass x0.5', 'friction 0.3', 'pose noise 1', 'pose noise 2')


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def pick(orders, k=4):
    rows = [(n, v['methods']['M0']['nf']) for n, v in orders.items()
            if v['viable'] and v['methods']['M0']['first'] != v['methods']['Joint-multi']['first']]
    return [n for n, _ in sorted(rows, key=lambda r: (-r[1], r[0]))[:k]]


def robust(trials, name, label):
    t = trials[name]['trials'][label]['0.005']
    return all(t[c]['held_v3'] for c in STANDARD)


def render_scene(xml, candidates=None, frame='start', candidate_colour=None, size=(640, 520), view=None):
    import mujoco
    from research_grasping.phase7 import physics as v3
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    part, palm = model.body('part').id, model.body('palm').id
    if frame == 'hold':  # the nominal trial's control, as in research_grasping.phase7.physics.trial, to the end of hold
        import re
        open_half = float(re.search(r'<body name="left" pos="0 ([-0-9.e]+) 0"', xml).group(1))
        s = v3.SCHEDULE
        marks = np.cumsum([s['settle'], s['close'], s['grip'], s['lift'], s['hold'], s['shake'], s['rest']])
        target = open_half - v3.PAD_THICKNESS/2 + v3.SQUEEZE
        start = data.mocap_pos[0].copy()
        dt = model.opt.timestep
        for i in range(int(round(marks[4]/dt))):
            t = i*dt
            data.ctrl[:] = np.clip((t - marks[0])/s['close'], 0, 1)*target
            lift = np.clip((t - marks[2])/s['lift'], 0, 1)
            data.mocap_pos[0] = start + np.array([0., 0., .10*(3*lift**2 - 2*lift**3)])
            mujoco.mj_step(model, data)
    r = mujoco.Renderer(model, size[1], size[0], max_geom=6000)
    cam = mujoco.MjvCamera()
    # fixed camera on the part's starting position (raised 5 cm for the hold frame, so table and lifted gripper show)
    cam.lookat[:] = model.body_pos[part] + (np.array([0., 0., .04]) if frame == 'hold' else 0.)
    cam.distance, cam.azimuth, cam.elevation = view or (.24, 135., -32.)
    opt = mujoco.MjvOption()
    r.update_scene(data, camera=cam, scene_option=opt)
    if candidates is not None:
        scn = r.scene
        for a, b, ok in candidates:
            if scn.ngeom >= scn.maxgeom:
                break
            g = scn.geoms[scn.ngeom]
            rgba = np.array(candidate_colour[ok], np.float32)
            mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_LINE, np.zeros(3), np.zeros(3), np.zeros(9), rgba)
            mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_LINE, 1.6, np.asarray(a, float), np.asarray(b, float))
            scn.ngeom += 1
    return r.render()


def styled(xml, pad_rgba):
    """Rendering-only attributes: colours, a light, the sky. No physical parameter changes."""
    xml = xml.replace('<geom name="table" type="plane"', '<geom name="table" type="plane" rgba=".86 .86 .84 1"')
    xml = xml.replace('type="mesh" mesh="p', 'rgba=".72 .74 .78 1" type="mesh" mesh="p')
    for p in ('padL', 'padR'):
        xml = xml.replace(f'<geom name="{p}" type="box"', f'<geom name="{p}" rgba="{pad_rgba}" type="box"')
    xml = xml.replace('<worldbody>', '<worldbody><light pos=".3 -.3 1.4" dir="-.2 .2 -1" diffuse=".75 .75 .75"/>'
                      '<light pos="-.4 .4 1.2" dir=".3 -.3 -1" diffuse=".35 .35 .35"/>', 1)
    xml = xml.replace('<asset>', '<asset><texture type="skybox" builtin="flat" rgb1="1 1 1" rgb2="1 1 1" width="16" height="16"/>', 1)
    xml = xml.replace('<mujoco>', '<mujoco><visual><headlight ambient=".35 .35 .35" diffuse=".3 .3 .3"/>'
                      '<global offwidth="1600" offheight="1600"/></visual>', 1)
    return xml


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--egad', required=True); ap.add_argument('--binary', required=True)
    ap.add_argument('--work', required=True); ap.add_argument('--out', required=True)
    a = ap.parse_args()
    from PIL import Image
    from research_grasping.phase5 import dynamics as v1
    from research_grasping.phase6 import physics as v2
    work, out = Path(a.work), Path(a.out)
    work.mkdir(parents=True, exist_ok=True)
    (out/'fig_egad').mkdir(parents=True, exist_ok=True)
    orders = json.loads(gzip.open(R2/'orders.json.gz').read())
    trials = json.loads(gzip.open(R2/'trials.json.gz').read())
    built = {r['name']: r for r in json.loads((R2/'built.json').read_text())['rows']}
    sel = json.loads((ROOT/'research/phase7/egad_selection.json').read_text())['primary']
    names = pick(orders)
    record = dict(rule='viable second-confirmation objects whose returned grasp differs between M0 and X; '
                       'the four with the most candidates examined by M0', objects=[])
    for name in names:
        pos = next(i for i, r in enumerate(sel) if f"egad_{r['cell']}" == name)
        pool = work/f'pool_{pos}'
        if not (pool/name/'cell.axisforge').exists():
            subprocess.run([sys.executable, '-I', str(ROOT/'tools/research/phase7/egad_prepare.py'), 'build', '--egad', a.egad,
                            '--selection', str(ROOT/'research/phase7/egad_selection.json'), '--binary', a.binary,
                            '--out', str(pool), '--jobs', '1', '--positions', str(pos), str(pos + 1)], check=True)
        cell, model = pool/name/'cell.axisforge', pool/name/'model.obj'
        assert sha(model) == built[name]['model_sha256'] and sha(cell) == built[name]['project_sha256'], name
        run = lambda *x: json.loads(subprocess.run([a.binary, *x], check=True, capture_output=True, text=True).stdout)
        m0 = run('plan', str(cell), name, '--json', '--nr-grasps', '1')
        xx = run('plan', str(cell), name, '--json', '--nr-grasps', '1', '--learned', str(FROZEN_X), '--order', 'joint')
        cands = run('research-candidates', str(cell), name)
        ref = orders[name]
        lab = lambda p: p['plans'][0]['candidate']['label'] if 'label' in p['plans'][0]['candidate'] else p['plans'][0]['label']
        first_m0 = m0['plans'][0].get('label') or lab(m0)
        first_x = xx['plans'][0].get('label') or lab(xx)
        assert len(cands) == ref['candidates'] == m0['candidatesTotal'], name
        assert m0['candidatesExamined'] == ref['methods']['M0']['nf'] and first_m0 == ref['methods']['M0']['first'], name
        assert xx['candidatesExamined'] == ref['methods']['Joint-multi']['nf'] and first_x == ref['methods']['Joint-multi']['first'], name
        R, t, g, tt = v1.part_pose(cell, name)
        pieces = [v1.read_obj(p) for p in sorted((pool/name/'collision').glob('model_collision_*.obj'),
                                                  key=lambda p: int(p.stem.split('_')[-1]))]
        cat = dict(center=[[c['candidate']['center'][k] for k in 'xyz'] for c in cands],
                   closing=[[c['candidate']['closing'][k] for k in 'xyz'] for c in cands],
                   center_offset=[c['candidate']['centerOffset'] if c['candidate']['centerOffset'] is not None else np.nan for c in cands])
        com, _ = v2.planner_com(cat)
        by_label = {c['candidate']['label']: c['candidate'] for c in cands}
        segs = []
        for c in cands:
            centre = np.array([c['candidate']['center'][ax] for ax in 'xyz'])
            closing = np.array([c['candidate']['closing'][ax] for ax in 'xyz'])
            closing, w = closing/np.linalg.norm(closing), c['candidate']['width']
            segs.append((centre - closing*w/2, centre + closing*w/2, bool(c['makeable'])))
        colour = {True: (0., .45, .70, .55), False: (.55, .55, .55, .35)}
        xml0, _ = v2.scene(pieces, R, t, tt, by_label[first_m0], g, com=com, torsion=.005)
        img = render_scene(styled(xml0, '0 0 0 0'), candidates=segs, candidate_colour=colour, view=(.2, 135., -35.))
        Image.fromarray(img).save(out/f'fig_egad/{name}_catalogue.png')
        for tag, label, rgba in (('m0', first_m0, '.90 .62 0 1'), ('x', first_x, '0 .45 .70 1')):
            xml, _ = v2.scene(pieces, R, t, tt, by_label[label], g, com=com, torsion=.005)
            img = render_scene(styled(xml, rgba), frame='hold', view=(.44, 135., -24.))
            Image.fromarray(img).save(out/f'fig_egad/{name}_{tag}.png')
        row = dict(name=name, position=pos, candidates=len(cands), gate_passed=sum(s[2] for s in segs),
                   m0=dict(examined=m0['candidatesExamined'], grasp=first_m0, robust=robust(trials, name, first_m0)),
                   x=dict(examined=xx['candidatesExamined'], grasp=first_x, robust=robust(trials, name, first_x)),
                   checks='model and cell SHA-256 = built.json; candidates, examined and returned grasp = orders.json.gz')
        record['objects'].append(row)
        print(name, row['m0'], row['x'], flush=True)
    (out/'fig_egad/record.json').write_text(json.dumps(record, indent=1) + '\n')
    yes = lambda b: 'robust' if b else 'not robust'
    cols = []
    for i, r in enumerate(record['objects']):
        n = r['name'].replace('egad_', '')
        cols.append(
            f"\\node[img] (c{i}) at ({i*41.5}mm,0) {{\\includegraphics[width=40mm]{{fig_egad/{r['name']}_catalogue.png}}}};\n"
            f"\\node[lab, above=0.5mm of c{i}, align=center] {{\\textbf{{{n}}}\\\\{r['candidates']} candidates\\\\{r['gate_passed']} pass the gate}};\n"
            f"\\node[img, below=1.2mm of c{i}] (m{i}) {{\\includegraphics[width=40mm]{{fig_egad/{r['name']}_m0.png}}}};\n"
            f"\\node[lab, below=0.3mm of m{i}] {{M0: {r['m0']['examined']} examined; {yes(r['m0']['robust'])}}};\n"
            f"\\node[img, below=4.6mm of m{i}] (x{i}) {{\\includegraphics[width=40mm]{{fig_egad/{r['name']}_x.png}}}};\n"
            f"\\node[lab, below=0.3mm of x{i}] {{X: {r['x']['examined']} examined; {yes(r['x']['robust'])}}};\n")
    tex = ("%% Generated by tools/editorial/make_egad_figure.py: real EGAD objects of the second confirmation, their catalogues\n"
           "%% and the grasps returned by M0 and X, rendered in the experiment's MuJoCo scene. Do not edit.\n"
           "\\documentclass[border=1pt]{standalone}\n\\usepackage[T1]{fontenc}\\usepackage{helvet}\\renewcommand{\\familydefault}{\\sfdefault}\n"
           "\\usepackage{graphicx,tikz}\\usetikzlibrary{positioning}\n\\begin{document}\\fontsize{7.5}{9}\\selectfont\n"
           "\\begin{tikzpicture}[img/.style={inner sep=0pt}, lab/.style={inner sep=0.5pt, font=\\fontsize{7.5}{9}\\selectfont}]\n"
           + ''.join(cols) +
           "\\node[anchor=east, font=\\bfseries] at ([xshift=-1mm]c0.west) {a};\n"
           "\\node[anchor=east, font=\\bfseries] at ([xshift=-1mm]m0.west) {b};\n"
           "\\node[anchor=east, font=\\bfseries] at ([xshift=-1mm]x0.west) {c};\n"
           "\\end{tikzpicture}\n\\end{document}\n")
    (out/'fig_egad.tex').write_text(tex)


if __name__ == '__main__':
    main()

# what the block-out built from photos and the true shapes, one folder a photo for view.py and sheet.py, and the question paired to each true shape whether it says it is there or not, picked with the truth's help; a built shape has the colour of the true shape it was matched to, an extra one is grey, a wall that would hide the side view is marked: python viewer/whole_picture.py <lessons.pt, or the folder of its pieces> <step.pt> <TAUGHT or UNSEEN, with the lessons' name if there are more> <how many photos, or their names> <their folder in the cache>; or the first look, the answers of best_answers.py, only what is taught, and how the loop ended: python viewer/whole_picture.py pushed <answers.pt> <the lessons' folder> <how many photos> <their folder in the cache> [read.pt of the loop]
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import torch
import trimesh
from scipy.spatial import cKDTree

from genpoint3d.inputs.blocks import mesh_of
from genpoint3d.inputs.real_things import scan_of, skin_of_all
from genpoint3d.model.player import in_the_world
from genpoint3d.model.scene import Build, Scene
from genpoint3d.model.whole_picture import QUESTIONS, scene_of, seen_most
from save import save_meshes

EXTRA, ON_IT = [150, 150, 150], .15
COLOURS = np.array([[228, 26, 28], [55, 126, 184], [77, 175, 74], [152, 78, 163], [255, 127, 0], [166, 86, 40], [247, 129, 191], [0, 170, 170], [200, 180, 0], [90, 90, 220], [140, 200, 60], [220, 90, 120], [120, 180, 255], [255, 190, 90], [150, 40, 40], [40, 120, 40]])
FLOOR_COLOUR = [214, 178, 120]


def posed(turns, shifts):
    poses = np.tile(np.eye(4), (*turns.shape[:2], 1, 1))
    poses[..., :3, :3], poses[..., :3, 3] = turns, shifts
    return poses


def saved_scene(path, scene, colours, blocks_side, *picture):
    shown = scene.there.nonzero()[:, 0].tolist()
    meshes = [SimpleNamespace(**dict(zip(("vertices", "vertex_normals", "uvs", "faces"), mesh_of(scene.knobs[i].double().numpy())))) for i in shown]
    save_meshes(path, meshes, [np.tile(colours[i], (len(mesh.vertices), 1)) for i, mesh in zip(shown, meshes)], posed(scene.turns[shown, None].numpy(), scene.middles[shown, None].numpy()), *picture, blocks_side=blocks_side[shown].numpy())


def shaded(colour, i):
    return [np.array(colour), .6 * np.array(colour), .55 * np.array(colour) + .45 * 255, .8 * np.array(colour)][i % 4]


# box: Every built shape has a shade of the colour of the real thing it stands on, grey on none
def coloured_as_the_things(scene, things, own):
    colours, shown = np.full((len(scene.there), 3), EXTRA), scene.there.nonzero()[:, 0]
    skins = [((things["skins"][things["asset"][j]] @ things["turns"][j].T) * things["sizes"][j] + things["stands"][j]).numpy() for j in own]
    points, of = skin_of_all([x[shown] for x in (scene.knobs, scene.turns, scene.middles)])
    away = np.stack([cKDTree(skin).query(points)[0] / things["sizes"][j].item() for skin, j in zip(skins, own)])
    many = np.zeros(len(own), int)
    for row, question in enumerate(shown.tolist()):
        off = np.median(away[:, of == row], 1)
        if (of == row).any() and off.min() < ON_IT:
            colours[question] = shaded(COLOURS[off.argmin() % len(COLOURS)], many[off.argmin()])
            many[off.argmin()] += 1
    return colours


def saved_things(path, floor, things, own, *picture):
    meshes, colours, poses = [SimpleNamespace(**dict(zip(("vertices", "vertex_normals", "uvs", "faces"), mesh_of(floor[0][0].double().numpy()))))], [FLOOR_COLOUR], [posed(floor[1][None].numpy(), floor[2][None].numpy())[0]]
    for i, j in enumerate(own):
        corners, walls, _ = scan_of(things["assets"][things["asset"][j]])
        scan = trimesh.Trimesh(corners * things["sizes"][j].item(), walls, process=False)
        meshes.append(SimpleNamespace(vertices=scan.triangles.reshape(-1, 3), vertex_normals=np.repeat(scan.face_normals, 3, 0), faces=np.arange(3 * len(walls)).reshape(-1, 3)))
        colours.append(COLOURS[i % len(COLOURS)]), poses.append(posed(things["turns"][j][None, None].numpy(), things["stands"][j][None, None].numpy())[0])
    save_meshes(path, meshes, [np.tile(colour, (len(mesh.vertices), 1)) for colour, mesh in zip(colours, meshes)], np.stack(poses), *picture, blocks_side=np.zeros(len(meshes), bool))


def told(lessons):
    pieces = sorted(Path(lessons).glob("*.pt")) if Path(lessons).is_dir() else [lessons]
    files = [torch.load(piece, weights_only=False, mmap=True) for piece in pieces]
    first = np.cumsum([0] + [len(kept["names"]) for kept in files]).tolist()
    return {k: torch.cat([kept[k] for kept in files]) for k in ("knobs", "turns", "at", "middle", "half", "huge", "seen")} | dict(picture=torch.cat([kept["picture"] + i for kept, i in zip(files, first)]), names=[name for kept in files for name in kept["names"]], things=[kept["things"] for kept in files if "things" in kept], first=first[:-1])


def main(lessons, step, part, photos, cache):
    kept, said = told(lessons), torch.load(step, map_location="cpu", weights_only=False)[part]
    few = seen_most(kept)
    true = {k: kept[k][few].float() for k in ("knobs", "turns", "at", "middle", "half")}
    huge, half = kept["huge"][few], true["half"][:, None]
    grown = torch.tensor([1, 1, 1, 0, 1, 0, 0, 0], dtype=bool)
    knobs = torch.where(grown, true["knobs"] * half, true["knobs"])
    pictures = said["pictures"].tolist()
    spread = torch.linspace(0, len(pictures) - 1, int(photos)).round().long().tolist() if photos.isdigit() else [pictures.index(kept["names"].index(name)) for name in photos.split(",")]
    for k in spread:
        picture = pictures[k]
        name, mine = kept["names"][picture], said["which"].div(QUESTIONS, rounding_mode="floor") == k
        folder = Path.home() / "scratch/cache" / cache
        scene = np.load(folder / f"{name}.scene.npz")
        first = (kept["picture"] == picture).nonzero()[0]
        floor = few.cumsum(0)[first] - 1 if few[first] and (scene["labels"] == 1).any() else -1
        rows, asked = said["rows"][mine], said["which"][mine] % QUESTIONS
        colours = np.array([FLOOR_COLOUR if row == floor else COLOURS[i % len(COLOURS)] for i, row in enumerate(rows)])
        of_question = np.full((QUESTIONS, 3), EXTRA)
        of_question[asked] = colours
        walls = huge[rows] & (rows != floor)
        blocks = torch.zeros(QUESTIONS, dtype=bool).index_put_((asked,), walls)
        height, width = scene["hw"]
        photo = cv2.imread(str(folder / f"{name}.png"))[:height, :, ::-1]
        out, seen_by = Path.home() / "outputs/show" / name, (np.eye(4)[None], scene["intrinsics"][0], photo[None])
        built = scene_of(*(said[k_].view(-1, QUESTIONS, *said[k_].shape[1:])[k] for k_ in ("raws", "sures", "place", "exists")))
        if kept["things"]:
            at = np.searchsorted(kept["first"], picture, "right") - 1
            things = kept["things"][at]
            own = (things["picture"] == picture - kept["first"][at]).nonzero()[:, 0].tolist()
            of_question = coloured_as_the_things(built, things, own)
            of_question[asked[rows == floor]] = FLOOR_COLOUR
            saved_things(out / "real.npz", (knobs[floor], true["turns"][floor], (true["middle"] + half * true["at"])[floor]), things, own, *seen_by)
        saved_scene(out / f"built_{Path(step).parent.name}_{Path(step).stem}.npz", built, of_question, blocks, *seen_by)
        saved_scene(out / "picked_with_the_truths_help.npz", replace(built, there=torch.isin(torch.arange(QUESTIONS), asked)), of_question, blocks, *seen_by)
        always = torch.ones(len(rows))
        saved_scene(out / "true.npz", Scene(knobs[rows], true["turns"][rows], (true["middle"] + half * true["at"])[rows], None, always, always > 0), colours, walls, *seen_by)
        print("saved", out, flush=True)


def pushed(answers, lessons, many, cache, read=""):
    said, kept, folder = torch.load(answers, weights_only=False), told(lessons), Path.home() / "scratch/cache" / cache
    here = {name: i for i, name in enumerate(kept["names"])}
    good = [row for row, picture in enumerate(said["pictures"].tolist()) if said["names"][picture] in here and (said["told"] & ~said["floor"])[row].any()]
    if read:
        loop = torch.load(read, weights_only=False, map_location="cpu")
        turns_of = [k for k in loop["kept"] if "unseen photos turn" in k]
        ended, begun = loop["kept"][turns_of[-1]][2], loop["names"][1]
    looks = torch.load(Path.home() / "outputs/whole_picture/loop_first/block_outs.pt", weights_only=False)
    for row in np.random.default_rng(0).choice(good, int(many), replace=False).tolist():
        picture = said["pictures"][row].item()
        name, one = said["names"][picture], slice(picture, picture + 1)
        i, at = here[name], np.searchsorted(kept["first"], here[name], "right") - 1
        things, scene = kept["things"][at], np.load(folder / f"{name}.scene.npz")
        own = (things["picture"] == i - kept["first"][at]).nonzero()[:, 0].tolist()
        lens = torch.load(sorted(Path(lessons).glob("*.pt"))[at], weights_only=False, mmap=True)["true_lens"][i - kept["first"][at]].view(1)
        ground = ((kept["picture"] == i) & kept["huge"]).nonzero()[0]
        half, grown = kept["half"][ground], torch.tensor([1, 1, 1, 0, 1, 0, 0, 0], dtype=bool)
        floor = torch.where(grown, kept["knobs"][ground] * half, kept["knobs"][ground]), kept["turns"][ground], kept["middle"][ground] + half * kept["at"][ground]
        height = scene["hw"][0]
        out, seen_by = Path.home() / "outputs/show" / name, (np.eye(4)[None], scene["intrinsics"][0], cv2.imread(str(folder / f"{name}.png"))[None, :height, :, ::-1])
        saved_things(out / "real.npz", floor, things, own, *seen_by)
        builds = {"first": (looks["raw"][one], looks["place"][one]), "answer": (said["raw"][row:row + 1], said["place"][row:row + 1])}
        if read:
            at = begun.index(name)
            builds["loop"] = ended["raw"][at:at + 1], ended["place"][at:at + 1]
        for title, (raw, place) in builds.items():
            there = said["told"][row] if title == "answer" else looks["there"][picture]
            knobs, turns, middles = (x[0] for x in in_the_world(Build(raw, place, there[None], looks["kind"][one]), looks["own"][one], lens).shapes())
            built = Scene(knobs, turns, middles, None, there.float(), there)
            colours = coloured_as_the_things(built, things, own)
            colours[said["floor"][row]] = FLOOR_COLOUR
            saved_scene(out / f"{title}.npz", built, colours, torch.zeros(QUESTIONS, dtype=bool), *seen_by)
        print(out, flush=True)


if __name__ == "__main__":
    pushed(*sys.argv[2:]) if sys.argv[1] == "pushed" else main(*sys.argv[1:])

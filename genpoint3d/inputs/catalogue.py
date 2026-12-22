"""Step 1, generate data: what clips are made of, by split: rooms, furniture, and the mass of each kind of scanned object."""

ROOMS = {
    "classroom": dict(blend="classroom_raw/classroom/classroom.blend", split="train", floor=("sol",), bounds=((-2.45, -4.6), (3.55, 3.2)), sun="sun", fill="exterior_fillLight",
                      licence="CC0, Christophe Seux, Blender demo files"),
    "italian_flat": dict(blend="italian_flat/italian_flat_ready.blend", source="italian_flat/flat-archiviz.blend", split="train", floor=("Floor Basement Floor",), bounds=((0.0, 0.0), (6.98, 9.9)), sun="Sun", fill=None,
                         licence="CC-BY, Flavio Della Tommasa, Blender demo files"),
    "archiviz": dict(blend="archiviz/archiviz_ready.blend", source="archiviz/archiviz.blend", show_hidden=True, keep_hidden=("Floor-Hidden", "Carpet"), drop_images=(), split="val",
                     floor=("FloorBoard", "FloorBoard.001"), bounds=((-0.03, -7.24), (6.38, 0.01)), sun="Sun", fill=None,
                     licence="CC0, Marek Moravec (bed by Lech Sokolowski), Blender demo files"),
    "barcelona_pavilion": dict(blend="barcelona/3d/pavillon_ready.blend", source="barcelona/3d/pavillon_barcelone_v1.2.blend", show_hidden=False, keep_hidden=(), drop_images=("water bump.jpg",), split="test", floor=("Cube.033", "Cube.042", "Cube.043"),
                               bounds=((-4.5, -7.8), (22.5, 4.5)), sun="Lamp.001", fill=None, licence="CC-BY, eMirage, Blender demo files"),
}

FURNITURE = {
    "cardboard_box_01": dict(use="occluder", split="train", mass=(4.0, 10.0), flat_top=True),
    "wooden_crate_01": dict(use="occluder", split="train", mass=(6.0, 15.0), flat_top=True),
    "Ottoman_01": dict(use="occluder", split="train", mass=(8.0, 15.0), flat_top=True),
    "metal_tool_chest": dict(use="occluder", split="train", mass=(20.0, 40.0), flat_top=True),
    "compost_bag_02": dict(use="occluder", split="train", mass=(10.0, 25.0), flat_top=False),
    "wooden_crate_02": dict(use="occluder", split="val", mass=(6.0, 15.0), flat_top=True),
    "chinese_stool": dict(use="occluder", split="val", mass=(3.0, 8.0), flat_top=True),
    "folding_wooden_stool": dict(use="occluder", split="test", mass=(2.0, 5.0), flat_top=True),
    "ClassicNightstand_01": dict(use="occluder", split="test", mass=(10.0, 20.0), flat_top=True),
    "painted_wooden_cabinet": dict(use="backdrop", split="train", mass=(30.0, 60.0), flat_top=False),
    "drawer_cabinet": dict(use="backdrop", split="train", mass=(40.0, 70.0), flat_top=False),
    "ArmChair_01": dict(use="backdrop", split="train", mass=(15.0, 30.0), flat_top=False),
    "GreenChair_01": dict(use="backdrop", split="val", mass=(6.0, 12.0), flat_top=False),
    "Sofa_01": dict(use="backdrop", split="test", mass=(40.0, 70.0), flat_top=False),
}

CATEGORY_MASS = {
    "Shoe": (0.15, 0.6),
    "Consumer Goods": (0.05, 0.8),
    "Toys": (0.03, 0.5),
    "Bottles and Cans and Cups": (0.05, 0.6),
    "Bag": (0.1, 0.8),
    "Media Cases": (0.08, 0.2),
    "Action Figures": (0.03, 0.3),
    "Board Games": (0.4, 1.5),
    "Legos": (0.15, 1.0),
    "Headphones": (0.2, 0.4),
    "Mouse": (0.06, 0.15),
    "Stuffed Toys": (0.05, 0.4),
    "Hat": (0.05, 0.2),
    "Camera": (0.3, 0.6),
    "Keyboard": (0.7, 1.4),
}

HARD, SOFT, BOXED, OTHER = (0.4, 0.6), (0.0, 0.1), (0.1, 0.3), (0.2, 0.4)
CATEGORY_BOUNCE = dict.fromkeys(CATEGORY_MASS, OTHER) | dict.fromkeys(("Toys", "Action Figures", "Legos"), HARD) | dict.fromkeys(("Bag", "Stuffed Toys", "Hat"), SOFT) | dict.fromkeys(("Board Games", "Media Cases"), BOXED)

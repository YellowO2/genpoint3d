# SVII-3D (2601.10535, Jan 2026)

What it does: finds ten or so fixed kinds of street things (signs, street lights, signals, bollards, hydrants, bins, cones, manholes) in sparse street photos, matches each across photos, and places it by crossing the viewing rays. Gives a point and a state, not a shape.

Numbers (table:localization, Wuhan and Shanghai): F1 0.848 and 0.839; place error 0.118 and 0.137 m on those found; street lights are the worst, 0.247 and 0.241 m; signs 0.106 and 0.139 m. Camera poses are given.

For us: the closest thing to "10 chosen kinds of street object, placed right", with placing by geometry instead of by depth.

No code link in the paper. Read: tables and part of the method.

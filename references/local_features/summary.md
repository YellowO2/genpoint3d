# Four papers that switch local reading on and off

New means kinds of shape never taught.

- Yang et al., 2208.02676: one picture to a mesh through points, no depth. Taught on 8 kinds, tested on 8 others, F taught / new (ablation table): with local picture notes 59.6 / 50.1, with one pooled list 51.0 / 35.5. Chamfer on new 6.7 against 37.3. One stage with local notes only 56.2 / 45.9. Read: tables.
- Any-Shot GIN, Xian et al. 2022: 13 kinds taught, through depth. F@.01 taught / new: ONet .25 / .15, DISN .33 / .20, SDFNet .42 / .31, GIN .47 / .40. Without its local 3D features new falls to .28, without depth to .25; with true depth .91 / .87. The further a kind is from the taught ones, the worse (correlation -.66). Read: tables.
- DISN, 1905.10711: a spot is projected into the picture and reads the notes there, signed distance out. Chairs, taught kinds only, overlap: whole-picture list 54.8, with local 55.3 (true camera) or 53.9 (its own camera). So local notes hardly show on taught kinds. Read: ablation.
- Local Implicit Grids (LIG), 2003.08981, and CoFie, 2406.03417: a code per small box, fitted to a given surface, not read from a picture. LIG taught on chairs only, F on 12 other kinds .692, one code .274. CoFie taught on 1,000 shapes, error on new kinds 3.18, one code 10.4. Read: tables.

LDIF, 1912.06126, warns: given the whole surface, 32 local codes beat one on new kinds (84.4 to 66.6), but guessed from one depth picture they fall to 32.1 (hpn/). Many codes do not help when all are guessed from one summary. Read: table.

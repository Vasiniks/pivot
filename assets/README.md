# Assets

Media for training and testing recognition. **Everything in here except this README and the
`.gitkeep` files is git-ignored**: footage and anything made from it never goes into the public
repo.

| Folder | What goes in it |
|---|---|
| `footage/youtube/` | Solves saved from YouTube or elsewhere. Prefer Creative Commons clips (YouTube search: Filters → Features → Creative Commons). |
| `footage/own/` | Your own recordings. |
| `footage/smartcube/` | Recordings made with a Bluetooth smart cube, with the cube's move log next to each video (same file name, `.json` or `.txt`). These give exact move labels. |
| `labels/` | Output of the labelling page: cube corners per frame and perspective tags per clip. |
| `textures/` | Cube tile textures and logo photos for realistic rendered training data. |
| `backgrounds/` | Photos of desks, rooms and hands without a cube, for rendered training data. |

## Footage

Any format ffmpeg reads (mp4, mov, webm, mkv). 10–60 s per clip. Name a clip however you like;
if you know any of these, add them to the name or to a same-named `.txt` next to it:

- the scramble, and whether the clip ends on the solved cube
- `mirrored` if it was recorded with a front (selfie) camera or a webcam that flips the image
- the camera position: `facing` (camera faces the solver), `pov` (over the shoulder or first
  person), `side`, `top` (top-down)

Variety beats volume: different people, hands, cubes (stickerless and stickered), rooms, lighting,
cameras, distances and camera positions. Near-identical clips add little.

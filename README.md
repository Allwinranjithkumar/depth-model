# Depth from a single photo

A small script that estimates the depth of a scene from one photo and shows the photo and its depth map. It uses the open [Depth Anything V2](https://github.com/DepthAnything/Depth-Anything-V2) model, which is not my work.

## Run it

1. Clone Depth Anything V2 and install its requirements.
2. Copy `image_show.py` into that folder.
3. Download the large checkpoint and save it as `checkpoints/depth_anything_v2_large.pth`.
4. Set `img_path` in the script to your photo.
5. Run `python image_show.py`.

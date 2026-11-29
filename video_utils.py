"""
Make videos playable everywhere.

OpenCV writes MP4 with the old "mp4v" codec, which Firefox/Chrome and many
players refuse to play. This re-encodes a file to H.264 (the universal format)
using the ffmpeg that comes with the imageio-ffmpeg package.

Convert existing files:   .venv/bin/python video_utils.py file1.mp4 file2.mp4 ...
"""
import os
import sys
import subprocess


def to_h264(path):
    import imageio_ffmpeg
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    tmp = path + ".h264.mp4"
    cmd = [ffmpeg, "-y", "-loglevel", "error", "-i", path,
           "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23",
           "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2",     # H.264 needs even width/height
           "-movflags", "+faststart", tmp]
    subprocess.run(cmd, check=True)
    os.replace(tmp, path)
    return path


if __name__ == "__main__":
    for f in sys.argv[1:]:
        to_h264(f)
        print(f"converted to H.264: {f}  ({os.path.getsize(f) / 1e6:.1f} MB)")

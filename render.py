"""Render a trained splat with ComfyUI's rasterizer, either at solved cameras or along an even circle."""
import argparse, inspect, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "ComfyUI"))
import av
import numpy as np
import pycolmap
import torch
import comfy_extras.nodes_gaussian_splat as gs
from splat import orbit_geometry

# our splats are trained by blending in display space with exact COLMAP cameras, so bypass the linear-light and look-at conversions
gs._srgb_to_linear = gs._linear_to_srgb = lambda x: x
gs._camera_basis = lambda info, dev: info["basis"]
# match how Brush draws while training: blur every splat by ~half a pixel (without it, tiny splats turn into speckles and dark fringes),
# don't thicken thin splats, and don't clip bright colours before blending. Measured against Brush's own images: 24 dB before, 36 dB after.
_src = inspect.getsource(gs._render_gaussian)
for _old, _new in {
    "ns = int(min(256, max(1, n // 1000)))": "ns = max(1, n // 200)",
    "cam_cov.diagonal(dim1=-2, dim2=-1).mean(-1) * 1e-3)": "cam_cov.diagonal(dim1=-2, dim2=-1).mean(-1) * 1e-5 + 0.5 * (zc / f) ** 2)",
    "t(rgb).clamp(0, 1)": "t(rgb).clamp_min(0)",
}.items():
    if _src.count(_old) != 1:
        raise RuntimeError("ComfyUI's splat renderer changed; update the patches in render.py")
    _src = _src.replace(_old, _new)
exec(_src, gs.__dict__)


def sh_basis(d):
    x, y, z = d.unbind(-1)
    return torch.stack([
        torch.full_like(x, 0.28209479177387814), -0.4886025119029199 * y, 0.4886025119029199 * z, -0.4886025119029199 * x,
        1.0925484305920792 * x * y, -1.0925484305920792 * y * z, 0.31539156525252005 * (3 * z * z - 1), -1.0925484305920792 * x * z,
        0.5462742152960396 * (x * x - y * y), -0.5900435899266435 * y * (3 * x * x - y * y), 2.890611442640554 * x * y * z,
        -0.4570457994644658 * y * (5 * z * z - 1), 0.3731763325901154 * z * (5 * z * z - 3), -0.4570457994644658 * x * (5 * z * z - 1),
        1.445305721320277 * z * (x * x - y * y), -0.5900435899266435 * x * (x * x - 3 * y * y)], -1)


class Splat:
    def __init__(self, ply):
        data = Path(ply).read_bytes()
        t = lambda a: torch.from_numpy(np.ascontiguousarray(a)).float().cuda()
        self.xyz, self.scale, self.rot, self.opacity, self.sh = map(t, gs._GAUSSIAN_PARSERS[gs._detect_splat_format(data)](data))

    def render(self, R, eye, focal, width, height, bg=(0.5, 0.5, 0.5)):
        """R is the COLMAP world-to-camera rotation (rows: right, down, forward)."""
        R, eye = torch.as_tensor(R, dtype=torch.float32).cuda(), torch.as_tensor(eye, dtype=torch.float32).cuda()
        # COLMAP puts pixel centres at +0.5, this rasterizer at 0: shear the camera axes to move the image by half a pixel
        R = torch.stack([R[0] - 0.5 / focal * R[2], R[1] - 0.5 / focal * R[2], R[2]])
        rgb = (sh_basis(torch.nn.functional.normalize(self.xyz - eye, dim=-1))[:, :self.sh.shape[1], None] * self.sh).sum(1) + 0.5
        info = {"basis": (eye, eye + R[2], R[0], R[1], R[2]), "fov": float(np.degrees(2 * np.arctan(min(width, height) / 2 / focal)))}
        img, mask = gs._render_gaussian(self.xyz, rgb, self.opacity, self.scale, self.rot, width, height, 1.0, bg, info)
        return img.float().cpu().numpy(), mask.float().cpu().numpy()


def rotation(axis, a):
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K


def even_orbit(rec, run, frames=124):
    """The first camera of the orbit carried around a perfect circle at constant speed: [(R, eye)], focal, image width."""
    ims, centre, axis = orbit_geometry(rec, run)
    R0, C0, cam = ims[0].cam_from_world().rotation.matrix(), ims[0].projection_center(), rec.cameras[ims[0].camera_id]
    path = []
    for k in range(frames):
        Q = rotation(axis, 2 * np.pi * k / (frames - 1))
        path.append((R0 @ Q.T, centre + Q @ (C0 - centre)))
    return path, cam.params[0], cam.width


def write_video(path, frames, crf=8):
    with av.open(str(path), "w") as f:
        h, w = frames[0].shape[:2]
        s = f.add_stream("libx264", rate=24)
        s.width, s.height, s.pix_fmt, s.options = w, h, "yuv420p", {"crf": str(crf)}
        for x in frames:
            f.mux(s.encode(av.VideoFrame.from_ndarray((x.clip(0, 1) * 255).round().astype(np.uint8), format="rgb24")))
        f.mux(s.encode())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("splat", help="folder name in splats/")
    p.add_argument("run", help="orbit whose circle to follow")
    p.add_argument("out", help="output .mp4")
    p.add_argument("--width", type=int, default=704)
    p.add_argument("--height", type=int, default=1344)
    a = p.parse_args()
    work = ROOT / "splats" / a.splat
    path, focal, w = even_orbit(pycolmap.Reconstruction(work / "sparse/0"), a.run)
    s = Splat(work / "splat.ply")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    write_video(a.out, [s.render(R, eye, focal * a.width / w, a.width, a.height)[0] for R, eye in path])

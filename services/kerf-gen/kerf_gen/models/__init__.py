"""The models a server can run, each a module of its own that says what it takes (`SPEC`, as
the Kerf generation API's ModelSpec) and makes a file (`generate`), and may load what it needs
before the server listens (`prepare`). What a model takes is said in its module and nowhere
else."""
import importlib


# The guides a request can hand a model that are no pass Kerf draws, by the name each is under
# in `guides` (a model reads one as `guide_<name>`), as the Kerf generation API names them
# (`kerf_generate_api::reads`): passes in one `.kpb` file, the picture without its
# meshes, a matte, how far the guide is to be believed, and camera-projected reference pixels
# on the authored 3D scene. Kerf writes the picture and the matte as passes inside the bundle,
# under the same names.
BUNDLE = "bundle"
BG = "bg"
MASK = "mask"
TRUST = "trust"
PROJECTED = "projected"
GUIDES = [BUNDLE, BG, MASK, TRUST, PROJECTED]


class Stopped(Exception):
    """A model stopped because it was asked to."""


# A model's name, as a `generate` line and `--model` name it, and its module.
# Custom neural posteriors (GLINT) run in their own Posterior v2 service (`imjunseong958-droid/glint`).
KNOWN = {
    "fake": "fake",
    "proxy-vfx": "proxy_vfx",
}


def load(name):
    """The model `name`, its module imported only once it is asked for."""
    if name not in KNOWN:
        raise SystemExit(f"no model `{name}`: the models are {', '.join(sorted(KNOWN))}")
    module = importlib.import_module(f"kerf_gen.models.{KNOWN[name]}")
    return module

"""The Kerf generation API as Kerf writes it (`contract.json`, which kerf-generate-api's
`contract` test writes from its types): this server reads what Kerf sends and answers as Kerf
reads it. A change to either side alone fails one test or the other."""
import functools
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import tempfile
import unittest

from kerf_gen import jobs as J
from kerf_gen import kpb2, models, posterior_v2, server

with open(os.path.join(os.path.dirname(__file__), "contract.json"), encoding="utf-8") as file:
    CONTRACT = json.load(file)


class ContractTest(unittest.TestCase):
    def test_a_request_kerf_sends_is_one_the_server_takes(self):
        request = CONTRACT["request"]
        store = server.Store(tempfile.mkdtemp())
        named = server.files_of(request)
        self.assertEqual(len(named), 5)
        self.assertIn("no file", server.refuse_request(request, {"fake": models.load("fake")}, store))
        for sha256 in named:
            with open(store.path(sha256), "wb") as file:
                file.write(b"sent")
        self.assertIsNone(server.refuse_request(request, {"fake": models.load("fake")}, store))
        here = server.with_paths(request, store)
        self.assertEqual(sorted(server.files_of(here)), sorted(store.path(sha) for sha in named))

    def test_what_the_server_answers_is_what_kerf_reads(self):
        self.assertEqual(server.api_info(), CONTRACT["info"])
        self.assertEqual(server.created(CONTRACT["created"]["id"]), CONTRACT["created"])
        self.assertEqual(server.refusal(CONTRACT["error"]["error"]), CONTRACT["error"])
        queued, running, done, failed, cancelled = CONTRACT["states"]
        jobs = J.Jobs()
        first = jobs.submit({})
        self.assertEqual(jobs.state(first), queued)
        jobs.take(timeout=0)
        jobs.progress(first, running["progress"], running["line"])
        self.assertEqual(jobs.state(first), running)
        jobs.done(first, done["out"])
        self.assertEqual(jobs.state(first), done)
        second = jobs.submit({})
        jobs.take(timeout=0)
        jobs.failed(second, failed["message"])
        self.assertEqual(jobs.state(second), failed)
        third = jobs.submit({})
        jobs.cancel(third)
        self.assertEqual(jobs.state(third), cancelled)
        preview = CONTRACT["preview"]
        self.assertIsInstance(preview["out"], str)
        self.assertEqual(len(preview["out"]), 64)
        self.assertIsInstance(preview["elapsed_ms"], (int, float))
        self.assertIn("stats", preview)

    def test_each_model_says_what_it_takes_in_the_words_kerf_reads(self):
        said = CONTRACT["models"]["models"][0]
        vocabulary = CONTRACT["reads"]
        reads = set(vocabulary["files"]) | set(vocabulary["others"])
        guide = re.compile(vocabulary["guide"])
        # A guide beside the first is a pass Kerf draws or one of the guides that are none, by
        # the names the models here read them under.
        self.assertEqual(models.GUIDES, vocabulary["guides"])
        reads |= {f"guide_{of}" for of in vocabulary["passes"] + vocabulary["guides"]}
        for name in models.KNOWN:
            listed = server.listing({name: models.load(name)})["models"][0]
            self.assertLessEqual(set(listed), set(said), name)
            for key, value in listed.items():
                kind = (int, float) if isinstance(said[key], (int, float)) else type(said[key])
                self.assertIsInstance(value, kind, f"{name}: {key}")
            for read in listed["reads"]:
                self.assertIn(read, reads, name)
                self.assertTrue(read in vocabulary["files"] + vocabulary["others"] or guide.match(read), read)


with open(os.path.join(os.path.dirname(__file__), "contract_v2.json"), encoding="utf-8") as file:
    CONTRACT_V2 = json.load(file)


class PosteriorV2ContractTest(unittest.TestCase):
    """Posterior v2 as Kerf writes it (`contract_v2.json`): the tensors, the container and the
    messages this server reads and writes are Kerf's, byte for byte."""

    def test_the_catalog_and_the_container_are_kerfs(self):
        said = [
            {key: row[key] for key in ("name", "stream", "dtype", "channels", "required")}
            for row in CONTRACT_V2["catalog"]
        ]
        self.assertEqual(kpb2.CATALOG, said)
        self.assertEqual([list(pair) for pair in kpb2.DTYPES.items()], CONTRACT_V2["dtypes"])
        self.assertEqual([[name, code] for code, name in enumerate(kpb2.CONTINUITY)], CONTRACT_V2["continuity"])
        self.assertEqual(posterior_v2.MODES, CONTRACT_V2["modes"])
        container = CONTRACT_V2["container"]
        self.assertEqual(
            (kpb2.FORMAT_VERSION, kpb2.HEADER_LEN, kpb2.ALIGN),
            (container["format_version"], container["header_len"], container["align"]),
        )
        self.assertEqual(kpb2.HOLDOUT_OBSERVATION_VERSION, container["holdout_observation_version"])
        self.assertEqual(kpb2.EVERY_OBSERVED_PIXEL, container["every_observed_pixel"])
        self.assertEqual({kind: magic.decode() for kind, magic in kpb2.MAGIC.items()}, container["magic"])
        self.assertEqual(posterior_v2.POSTERIOR_VERSION, CONTRACT_V2["posterior"])
        self.assertEqual(posterior_v2.VERSION_HEADER, CONTRACT_V2["version_header"])
        self.assertEqual(posterior_v2.FRAMES_CONTENT_TYPE, CONTRACT_V2["content_types"]["frames"])
        self.assertEqual(posterior_v2.KPB2_CONTENT_TYPE, CONTRACT_V2["content_types"]["kpb2"])
        for value, bits in CONTRACT_V2["f16"]:
            self.assertEqual(kpb2.f16_bits(value), bits, value)

    def test_a_file_kerf_writes_reads_here_and_is_written_again_byte_for_byte(self):
        written = bytes.fromhex(CONTRACT_V2["kpb2_file"])
        container = kpb2.parse(written, "file")
        container.verify_hashes()
        values = CONTRACT_V2["kpb2_file_values"]
        for name in ("depth", "entity_id", "obs_source_frame", "exposure_mask"):
            self.assertEqual(container.values(name), values[name], name)
        for name in ("direct_radiance", "target_rgb"):
            self.assertEqual(container.values(name), [float(v) for v in values[name]], name)
        for entry in container.entries:
            self.assertEqual((container.data_offset + entry["offset"]) % 64, 0, entry["name"])
        self.assertEqual(kpb2.verify_cross_time_holdout(container), values["holdout_report"])
        again = kpb2.encode(
            "file",
            container.manifest,
            [
                {"name": e["name"], "dtype": e["dtype"], "shape": e["shape"], "data": bytes(container.data(e["name"]))}
                for e in container.entries
            ],
        )
        self.assertEqual(again, written)
        # Cut anywhere, or of a later version, it is refused, never misread.
        for length in range(0, len(written), 7):
            with self.assertRaises(kpb2.Kpb2Error):
                kpb2.parse(written[:length], "file")
        later = bytearray(written)
        later[4:8] = (3).to_bytes(4, "little")
        with self.assertRaisesRegex(kpb2.Kpb2Error, "version 3"):
            kpb2.parse(bytes(later), "file")
        changed = bytearray(written)
        changed[container.data_offset + 1] ^= 0x5A
        with self.assertRaisesRegex(kpb2.Kpb2Error, "SHA-256"):
            kpb2.parse(bytes(changed), "file").verify_hashes()

    def test_a_holdout_is_judged_here_as_kerf_judges_it(self):
        for case in CONTRACT_V2["holdout_cases"]:
            with self.subTest(case["name"]):
                container = kpb2.parse(bytes.fromhex(case["file"]), "file")
                if case["verdict"] == "refused":
                    with self.assertRaises(kpb2.Kpb2Error):
                        kpb2.verify_cross_time_holdout(container)
                else:
                    self.assertEqual(kpb2.verify_cross_time_holdout(container), case["verdict"])

    def test_a_number_is_written_here_as_kerf_writes_it(self):
        self.assertEqual(kpb2.canonical(CONTRACT_V2["numbers"]).decode(), CONTRACT_V2["numbers_written"])
        for unsaid in (float("nan"), float("inf"), -float("inf")):
            with self.assertRaises(ValueError):
                kpb2.canonical({"rms": unsaid})
        with self.assertRaises(kpb2.Kpb2Error):
            written = bytearray(kpb2.encode("response", {"elapsed_ms": 1.0}, []))
            at = bytes(written).index(b"1.0")
            written[at:at + 3] = b"NaN"
            kpb2.parse(bytes(written), "response")

    def test_frames_kerf_sends_read_here_with_their_stream_c_deltas(self):
        body = bytes.fromhex(CONTRACT_V2["request_frames"])
        frames = kpb2.split(body, "request")
        self.assertEqual([frame.seq_id for frame in frames], [0, 1, 2])
        self.assertEqual([frame.continuity for frame in frames], ["continuous", "cut", "continuous"])
        whole = None
        for frame, expected in zip(frames, CONTRACT_V2["request_stream_c"]):
            whole = posterior_v2.merge_patch(whole, frame.manifest["stream_c"])
            self.assertEqual(whole, expected)
            self.assertEqual(frame.entry("footage_rgb")["slab"], "3" * 64)
            self.assertIsNone(frame.data("footage_rgb"))
        # Written again here, the frames are the bytes Kerf wrote.
        again = b"".join(
            kpb2.encode(
                "request",
                frame.manifest,
                [
                    {"name": e["name"], "dtype": e["dtype"], "shape": e["shape"],
                     "data": None if "slab" in e else bytes(frame.data(e["name"])), "slab": e.get("slab")}
                    for e in frame.entries
                ],
                seq_id=frame.seq_id,
                continuity=frame.continuity,
            )
            for frame in frames
        )
        self.assertEqual(again, body)
        response = kpb2.parse(bytes.fromhex(CONTRACT_V2["response_frame"]), "response")
        response.verify_hashes()
        self.assertEqual(response.seq_id, 1)
        self.assertEqual(response.values("confidence"), [i / 8 for i in range(8)])

    def test_a_session_kerf_drives_is_answered_frame_by_frame(self):
        script = CONTRACT_V2["session_stream"]
        service = posterior_v2.Service(tempfile.mkdtemp())
        width, height = script["size"]
        opened = service.open({"model": "kerf-reference", "size": [width, height],
                               "chunk_frames": script["chunk_frames"]})
        expected = iter(script["frames"])
        sent_slabs = set()
        for chunk, body in enumerate(script["chunks"]):
            for slab in script["slabs"]:
                if slab["before_chunk"] == chunk:
                    data = bytes.fromhex(slab["bytes"])
                    self.assertEqual(hashlib.sha256(data).hexdigest(), slab["sha256"])
                    self.assertNotIn(slab["sha256"], sent_slabs, "a slab is sent once")
                    sent_slabs.add(slab["sha256"])
                    with open(service.slab(slab["sha256"]), "wb") as file:
                        file.write(data)
            session, frames = service.stream(opened["session_id"], bytes.fromhex(body))
            answered = [kpb2.parse(frame, "response")
                        for frame in service.answers(opened["session_id"], session, frames)]
            for frame, made in zip(frames, answered):
                said = next(expected)
                self.assertEqual((frame.seq_id, frame.continuity), (said["seq_id"], said["continuity"]))
                for entry in frame.entries:
                    placed = said["tensors"][entry["name"]]
                    if placed == "inline":
                        self.assertNotIn("slab", entry)
                    else:
                        # Named only once it was sent.
                        self.assertEqual(entry["slab"], placed["slab"])
                        self.assertIn(entry["slab"], sent_slabs)
                self.assertEqual(made.seq_id, frame.seq_id)
                self.assertNotIn("error", made.manifest)
                # The model forgets what it kept exactly where a frame is a cut or a seek.
                self.assertEqual(made.manifest["extra"]["reference"]["flushed"],
                                 said["continuity"] in ("cut", "seek"))
        self.assertIsNone(next(expected, None))
        self.assertEqual(service.close(opened["session_id"])["frames"], len(script["frames"]))

    def test_what_the_server_answers_is_what_kerf_reads(self):
        said = posterior_v2.capabilities(posterior_v2.MODELS)
        kerf = CONTRACT_V2["capabilities"]
        self.assertLessEqual(set(said), set(kerf))
        self.assertEqual(said["tensors"], kerf["tensors"])
        self.assertEqual(said["dtypes"], kerf["dtypes"])
        for model in said["models"]:
            self.assertLessEqual(set(model), set(kerf["models"][0]))
            for key, value in model.items():
                self.assertIsInstance(value, type(kerf["models"][0][key]), key)
            self.assertLessEqual(set(model["modes"]), set(posterior_v2.MODES))
            for name in model["required"] + model["optional"] + model["outputs"]:
                self.assertIn(name, kpb2.SPEC)
        service = posterior_v2.Service(tempfile.mkdtemp())
        asked = CONTRACT_V2["session_open"]
        with self.assertRaisesRegex(posterior_v2.Refused, "PUT /v2/slabs"):
            service.open(asked)
        width, height = asked["paired_refs"][0]["size"]
        for key, dtype, channels in (("ref_rgb", "f16", 3), ("ref_canonical_xyz", "f32", 3)):
            with open(service.slab(asked["paired_refs"][0][key]), "wb") as file:
                file.write(b"\0" * kpb2.byte_length(dtype, [1, height, width, channels]))
        opened = service.open(asked)
        self.assertEqual(set(opened), set(CONTRACT_V2["session_opened"]))
        self.assertEqual(set(service.close(opened["session_id"])), set(CONTRACT_V2["session_closed"]))


def _kerf_binary():
    """The `kerf` to run: `KERF_BIN`, else one Cargo built for this checkout, else on the path."""
    if os.environ.get("KERF_BIN"):
        return os.environ["KERF_BIN"]
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
    targets = [os.environ.get("CARGO_TARGET_DIR"), os.path.join(root, "target")]
    for target in filter(None, targets):
        for profile in ("debug", "release"):
            found = os.path.join(target, profile, "kerf")
            if os.access(found, os.X_OK):
                return found
    return shutil.which("kerf")


@functools.lru_cache(maxsize=None)
def _kerf_packs():
    """The `kerf` to run where it can pack: one built before `kerf posterior pack` cannot."""
    found = _kerf_binary()
    if not found:
        return None
    try:
        done = subprocess.run([found, "posterior", "pack", "--help"], capture_output=True, timeout=60)
    except OSError:
        return None
    return found if done.returncode == 0 else None


# Six frames, a cut after the third: a room the scene is inside, a box, a ball that moves, and a
# camera that moves and then another.
_SCENE = """kerf 1
project name="pack"
sequence s1 rate=24 size=64x36 audio=48000
  track V1 video
    clip room gen=mesh@1 at=0f dur=6f role=shell
      set kind=box width=4 length=5 height=2.5 z=0.5 color=#8899aa
  track V2 video
    clip crate gen=mesh@1 at=0f dur=6f
      set kind=box width=0.4 length=0.4 height=0.4 z=0.4 x=-0.1 color=#cc7733 rotate_y=30
  track V3 video
    clip orb gen=mesh@1 at=0f dur=6f
      set kind=sphere width=0.3 length=0.3 height=0.3 color=#44aa66 x={0f:0.1 5f:0.3} z={0f:0.2 5f:0.5}
  track V4 video
    clip key gen=light@1 at=0f dur=6f
      set kind=directional x=1 y=-1 z=0.5 intensity=1.5
  track V5 video
    clip cam1 gen=camera@1 at=0f dur=3f
      set x={0f:-0.05 2f:0.05} pan={0f:-5 2f:5} fov=50
    clip cam2 gen=camera@1 at=3f dur=3f
      set x=0.2 y=-0.1 z=0.1 pan=-15 tilt=-10 fov=45
"""


@unittest.skipUnless(_kerf_packs(), "no kerf binary that packs: build it with `cargo build -p kerf-cli`, "
                                    "or set KERF_BIN")
class PackedByKerfTest(unittest.TestCase):
    """A `.kpb2` file `kerf posterior pack` writes reads here as the catalog says, and what this
    reader finds in it is what Kerf found."""

    @classmethod
    def setUpClass(cls):
        cls.dir = tempfile.mkdtemp()
        cls.document = os.path.join(cls.dir, "project.kerf")
        with open(cls.document, "w", encoding="utf-8") as file:
            file.write(_SCENE)

    def kerf(self, *args, fails=False):
        done = subprocess.run([_kerf_packs(), *args], capture_output=True, text=True, timeout=600,
                              env={**os.environ, "KERF_GPU": "0"})
        if fails:
            self.assertNotEqual(done.returncode, 0, done.stdout)
            return None
        self.assertEqual(done.returncode, 0, done.stderr)
        return json.loads(done.stdout)

    def packed(self, name, *args):
        out = os.path.join(self.dir, name)
        report = self.kerf("posterior", "pack", self.document, "--cpu", "-o", out, *args)
        with open(out, "rb") as file:
            written = file.read()
        self.assertEqual(report["bytes"], len(written))
        container = kpb2.parse(written, "file")
        container.verify_hashes()
        return report, container, written

    def test_each_tensor_is_the_catalogs_and_the_frames_follow_the_shots(self):
        report, container, _ = self.packed("plain.kpb2", "--frames", "0..6")
        catalog = {row["name"]: row for row in CONTRACT_V2["catalog"]}
        frames, (width, height) = report["frames"], report["size"]
        self.assertEqual((frames, width, height), (6, 64, 36))
        self.assertEqual([entry["name"] for entry in container.entries], report["tensors"])
        for entry in container.entries:
            row = catalog[entry["name"]]
            self.assertEqual(entry["dtype"], row["dtype"], entry["name"])
            self.assertEqual(entry["shape"], [frames, height, width, row["channels"]], entry["name"])
        names = {entry["name"] for entry in container.entries}
        for row in CONTRACT_V2["catalog"]:
            if row["required"] and row["stream"] in ("photometric", "geometric"):
                self.assertIn(row["name"], names)
        stream_c = container.manifest["stream_c"]
        self.assertEqual([c["clock"]["continuity"] for c in stream_c],
                         ["seek", "continuous", "continuous", "cut", "continuous", "continuous"])
        self.assertEqual([c["clock"]["shot_id"] for c in stream_c], ["cam1"] * 3 + ["cam2"] * 3)
        # Where a pixel sees no surface it is that of no mesh, at no depth and no place.
        depth, ids, world = container.values("depth"), container.values("entity_id"), container.values("world_xyz")
        seen = {entry["inst_id"] for c in stream_c for entry in c["entities"]}
        self.assertTrue(seen)
        for pixel, (far, which) in enumerate(zip(depth, ids)):
            if which == 0:
                self.assertEqual(far, math.inf)
                self.assertTrue(all(math.isnan(v) for v in world[pixel * 3:pixel * 3 + 3]))
            else:
                self.assertIn(which, seen)
                self.assertTrue(0 < far < math.inf)
        path = os.path.join(self.dir, "plain.kpb2")
        inspected = self.kerf("posterior", "inspect", "--verify", path)
        self.assertEqual((inspected["frames"], inspected["size"]), (frames, [width, height]))
        # A file changed after it was written is refused, with a failing exit.
        with open(path, "rb") as file:
            changed = bytearray(file.read())
        changed[-100] ^= 0x01
        with open(path, "wb") as file:
            file.write(changed)
        self.kerf("posterior", "inspect", "--verify", path, fails=True)

    def test_a_file_with_paired_references_is_one_the_server_takes(self):
        report, container, written = self.packed("refs.kpb2", "--frames", "0..6",
                                                 "--ref", "2:orb", "--ref", "0:crate")
        path = os.path.join(self.dir, "refs.kpb2")
        frames, (width, height) = report["frames"], report["size"]
        held = container.references()
        said = container.manifest["extra"]["kerf"]["refs"]["held"]
        self.assertEqual([(about["frame"], about["clip"]) for about in said], [(2, "orb"), (0, "crate")])
        self.assertEqual(report["refs"], said)
        named = container.manifest["stream_c"][0]["paired_refs"]
        self.assertEqual(len(held), 2)
        entities = {entity["clip"]: entity["inst_id"] for entity in container.manifest["extra"]["kerf"]["entities"]}
        catalog = {row["name"]: row for row in CONTRACT_V2["catalog"]}
        for reference, one, about in zip(named, held, said):
            self.assertEqual(reference["size"], [width, height])
            self.assertEqual(reference["entity_id"], entities[about["clip"]])
            for key in ("ref_rgb", "ref_canonical_xyz", "ref_mask"):
                row, entry = catalog[key], container.entry(key)
                self.assertEqual((entry["dtype"], entry["shape"]), (row["dtype"], [2, height, width, row["channels"]]))
                self.assertEqual(len(one[key]), kpb2.byte_length(row["dtype"], [1, height, width, row["channels"]]))
                self.assertEqual(kpb2.sha256(one[key]), reference[key])
            # Where its mask keeps a pixel, its place at rest is its frame's, byte for byte.
            keeps = bytes(one["ref_mask"])
            self.assertEqual(keeps.count(255), about["pixels"])
            self.assertEqual(keeps.count(255) + keeps.count(0), width * height)
            self.assertGreater(about["pixels"], 0)
            rest = bytes(one["ref_canonical_xyz"])
            start = about["frame"] * len(rest)
            frame = bytes(container.data("canonical_xyz")[start:start + len(rest)])
            for pixel, kept in enumerate(keeps):
                if kept:
                    self.assertEqual(rest[pixel * 12:pixel * 12 + 12], frame[pixel * 12:pixel * 12 + 12])
            self.assertEqual(set(about["gauge"]), {"rest_box_m", "clip_height_m", "metres_per_frame_height"})
        # Every frame names them, and every other tensor is still one slice a frame.
        for stream_c in container.manifest["stream_c"]:
            self.assertEqual(stream_c["paired_refs"], named)
        for entry in container.entries:
            if catalog[entry["name"]]["stream"] != "reference":
                self.assertEqual(entry["shape"][0], frames, entry["name"])
        # A session is opened with them once their slabs are sent, as Kerf sends them.
        service = posterior_v2.Service(tempfile.mkdtemp())
        chunk = posterior_v2.MODELS["kerf-reference"].CAPABILITIES["supported_chunk_frames"][0]
        asked = {"model": "kerf-reference", "size": [width, height], "chunk_frames": chunk, "paired_refs": named}
        with self.assertRaisesRegex(posterior_v2.Refused, "PUT /v2/slabs"):
            service.open(asked)
        for one in held:
            for data in one.values():
                with open(service.slab(kpb2.sha256(data)), "wb") as file:
                    file.write(data)
        self.assertEqual(service.close(service.open(asked)["session_id"])["frames"], 0)
        # The file whole is one the server makes frames of, keeping its references.
        made = kpb2.parse(service.posterior(written, None), "file")
        made.verify_hashes()
        self.assertEqual(made.manifest["frames"], frames)
        self.assertEqual(made.entry("hdr_linear_rgb")["shape"], [frames, height, width, 3])
        kept = [frame["extra"]["reference"]["long_term_entries"] for frame in made.manifest["extra"]["frames"]]
        seen = {entity["inst_id"] for c in container.manifest["stream_c"][:1] for entity in c["entities"]}
        self.assertEqual(kept[0], len(seen) + 2)
        # A frame that names a reference the file does not hold is refused.
        other = dict(container.manifest)
        other["stream_c"] = [dict(c, paired_refs=[dict(named[0], ref_rgb="0" * 64)]) for c in other["stream_c"]]
        rewritten = kpb2.encode("file", other, [
            {"name": e["name"], "dtype": e["dtype"], "shape": e["shape"], "data": bytes(container.data(e["name"]))}
            for e in container.entries
        ])
        with self.assertRaisesRegex(posterior_v2.Refused, "the file holds none"):
            service.posterior(rewritten, None)
        # A dataset's frame has its Stream C's references by name, and no slice of them.
        dataset = kpb2.Kpb2Dataset([path], targets_only=False)
        try:
            last = dataset[frames - 1]
            self.assertEqual(last["stream_c"]["paired_refs"], named)
            self.assertNotIn("ref_rgb", last)
            self.assertIn("canonical_xyz", last)
        finally:
            dataset.close()
        inspected = self.kerf("posterior", "inspect", "--verify", path)
        self.assertEqual([(found["clip"], found["held"], found["frames_naming"]) for found in inspected["paired_refs"]],
                         [("orb", True, frames), ("crate", True, frames)])
        self.assertEqual([found["gauge"] for found in inspected["paired_refs"]], [about["gauge"] for about in said])
        # Nor is a reference of what is no mesh, or of no frame, packed.
        for wrong in ("0:cam1", "9:orb", "orb"):
            self.kerf("posterior", "pack", self.document, "--cpu", "--ref", wrong, "-o",
                      os.path.join(self.dir, "wrong.kpb2"), fails=True)
            self.assertFalse(os.path.exists(os.path.join(self.dir, "wrong.kpb2")))

    def test_a_held_out_frame_is_judged_here_as_kerf_judged_it(self):
        report, container, _ = self.packed("held.kpb2", "--holdout", "anchors=near2,seed=7,exposure=0.75,patch=8")
        here = kpb2.verify_cross_time_holdout(container)
        self.assertEqual(here, {"targets": 6, "observed": report["observed"], "unobserved": report["unobserved"]})
        self.assertGreater(here["observed"], 0)
        kerf = self.kerf("posterior", "inspect", "--verify", os.path.join(self.dir, "held.kpb2"))
        self.assertEqual(kerf["cross_time_holdout"], here)
        # An unobserved pixel is one no other frame saw, and no frame is its own observation.
        sources = container.values("obs_source_frame")
        precision = container.values("precision")
        pixels = len(sources) // 6
        for at, source in enumerate(sources):
            self.assertNotEqual(source, at // pixels)
            self.assertEqual(precision[at] > 0, source >= 0)
            self.assertTrue(math.isfinite(precision[at]))
        # How finely each pixel's surface was sampled is there, and nothing of it where unobserved.
        self.assertEqual(container.entry("anisotropy")["shape"], [6, 36, 64, 3])
        metric = container.values("anisotropy")
        for at, source in enumerate(sources):
            if source < 0:
                self.assertEqual(metric[at * 3:at * 3 + 3], [0.0, 0.0, 0.0])
        self.assertEqual(container.manifest["cross_time_holdout"]["observation_version"],
                         kpb2.HOLDOUT_OBSERVATION_VERSION)

    def test_a_dataset_of_a_held_out_file_is_of_its_targets(self):
        _, container, _ = self.packed("listed.kpb2", "--holdout", "anchors=0+3+5,nearest=1")
        roles = [c["extra"]["role"] for c in container.manifest["stream_c"]]
        self.assertEqual(roles, ["anchor", "target", "target", "anchor", "target", "anchor"])
        targets = container.manifest["cross_time_holdout"]["targets"]
        self.assertEqual([(t["frame"], t["anchors"]) for t in targets], [(1, [0]), (2, [3]), (4, [3])])
        path = os.path.join(self.dir, "listed.kpb2")
        dataset = kpb2.Kpb2Dataset([path])
        try:
            self.assertEqual([dataset[i]["stream_c"]["extra"]["frame"] for i in range(len(dataset))], [1, 2, 4])
            self.assertTrue(all(dataset[i]["stream_c"]["extra"]["role"] == "target" for i in range(len(dataset))))
        finally:
            dataset.close()
        every = kpb2.Kpb2Dataset([path], targets_only=False)
        try:
            self.assertEqual(len(every), 6)
        finally:
            every.close()
        # Nor is a pack past the sequence's end written.
        self.kerf("posterior", "pack", self.document, "--frames", "0..7", "-o",
                  os.path.join(self.dir, "past.kpb2"), fails=True)
        self.assertFalse(os.path.exists(os.path.join(self.dir, "past.kpb2")))


if __name__ == "__main__":
    unittest.main()

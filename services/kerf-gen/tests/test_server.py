"""The server as a client speaks to it."""
import hashlib
import http.client
import json
import os
import tempfile
import threading
import unittest

from kerf_gen import keys, kpb2, posterior_v2, server

with open(os.path.join(os.path.dirname(__file__), "contract_v2.json"), encoding="utf-8") as file:
    CONTRACT_V2 = json.load(file)


def stream_c(frame, continuity, threshold=None):
    """A whole Stream C of a 4×2 frame."""
    return {
        "camera": {
            "intrinsics": {"fx": 4.5, "fy": 4.5, "cx": 2.0, "cy": 1.0, "width": 4, "height": 2},
            "world_from_camera": {"rotation_wxyz": [1.0, 0.0, 0.0, 0.0], "translation_m": [0.0, 0.0, -3.0]},
        },
        "clock": {
            "time_flicks": frame * 29_400_000, "dt_flicks": 29_400_000, "speed_ratio": 1.0,
            "shot_id": "s1", "continuity": continuity,
        },
        "entities": [{"inst_id": 7}],
        "policy": {"mode": "forward", **({} if threshold is None else {"preserve_observed_min_precision": threshold})},
    }


class PosteriorV2ServerTest(unittest.TestCase):
    """Posterior v2 as a client speaks to the server: refused without the key and the version,
    slabs sent once, a session's frames answered with what a cut forgets, and files in batch."""

    def setUp(self):
        self.data = tempfile.mkdtemp()
        self.key = keys.add(self.data, "test")
        self.httpd = server.make_server(self.data, "127.0.0.1:0")
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        self.port = self.httpd.server_address[1]

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()

    def ask(self, method, path, body=None, key=None, version="2"):
        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        headers = {}
        if key != "":
            headers["Authorization"] = f"Bearer {self.key if key is None else key}"
        if version is not None:
            headers[posterior_v2.VERSION_HEADER] = version
        if isinstance(body, (dict, list)):
            body = json.dumps(body).encode()
        connection.request(method, path, body=body, headers=headers)
        response = connection.getresponse()
        data = response.read()
        connection.close()
        if data and response.getheader("Content-Type") == "application/json":
            return response.status, json.loads(data)
        return response.status, data

    def frame(self, seq_id, continuity, patch, tensors):
        return kpb2.encode("request", {"stream_c": patch}, tensors, seq_id=seq_id, continuity=continuity)

    def test_every_route_takes_the_key_and_only_the_key(self):
        wrong = "kg_not-a-key-of-its"
        routes = CONTRACT_V2["paths"] + CONTRACT_V2["paths_named"]
        for asked in routes:
            for key in ["", wrong]:
                status, said = self.ask(asked["method"], asked["path"], key=key)
                self.assertEqual(status, 401, asked)
                if asked["method"] != "HEAD":
                    self.assertIn("API key", said["error"])
                    self.assertNotIn(self.key, json.dumps(said))
            status, said = self.ask(asked["method"], asked["path"], body=b"" if asked["method"] in ("POST", "PUT") else None)
            self.assertNotEqual(status, 401, asked)
            # A path it has, asked with nothing in it, is refused for what it was sent, not as
            # no such path.
            if isinstance(said, dict):
                self.assertNotEqual(said.get("error"), "no such path in Posterior v2", asked)
                self.assertNotIn(self.key, json.dumps(said))
        status, said = self.ask("GET", "/v2/capabilities", version=None)
        self.assertEqual(status, 400)
        self.assertIn("X-Kerf-Posterior-Version: 2", said["error"])
        self.assertEqual(self.ask("GET", "/v2/capabilities", version="3")[0], 400)
        status, said = self.ask("GET", "/v2/capabilities")
        self.assertEqual(status, 200)
        self.assertEqual(said["posterior"], 2)
        # Nothing is served beside it.
        self.assertEqual(self.ask("GET", "/v1", version=None)[0], 404)
        # A key made while it runs is taken at once.
        later = keys.add(self.data, "later")
        self.assertEqual(self.ask("GET", "/v2/capabilities", key=later)[0], 200)

    def test_a_slab_is_kept_once_by_its_sha256(self):
        data = b"a background plate"
        sha256 = hashlib.sha256(data).hexdigest()
        self.assertEqual(self.ask("HEAD", f"/v2/slabs/{sha256}")[0], 404)
        wrong = hashlib.sha256(b"another").hexdigest()
        self.assertEqual(self.ask("PUT", f"/v2/slabs/{wrong}", data)[0], 400)
        self.assertEqual(self.ask("PUT", f"/v2/slabs/{sha256}", data), (201, {"sha256": sha256}))
        self.assertEqual(self.ask("HEAD", f"/v2/slabs/{sha256}")[0], 200)
        self.assertEqual(self.ask("GET", f"/v2/slabs/{sha256}"), (200, data))

    def test_a_session_keeps_what_is_observed_and_forgets_its_short_term_state_at_a_cut(self):
        width, height = 4, 2
        footage = [0.25 * (i % 5) for i in range(width * height * 3)]
        footage_bytes = kpb2.pack("f16", footage)
        sha256 = hashlib.sha256(footage_bytes).hexdigest()
        self.assertEqual(self.ask("PUT", f"/v2/slabs/{sha256}", footage_bytes)[0], 201)
        # Pixels 0..3 are observed (precision 9), the rest are not (precision 0.5).
        precision = kpb2.pack("f32", [9.0] * 4 + [0.5] * 4)
        status, opened = self.ask(
            "POST", "/v2/sessions", {"model": "kerf-reference", "size": [width, height], "chunk_frames": 4}
        )
        self.assertEqual(status, 201, opened)

        def tensors(level):
            return [
                {"name": "direct_radiance", "dtype": "f16", "shape": [1, height, width, 3],
                 "data": kpb2.pack("f16", [level] * (width * height * 3))},
                {"name": "footage_rgb", "dtype": "f16", "shape": [1, height, width, 3], "slab": sha256},
                {"name": "footage_alpha", "dtype": "f16", "shape": [1, height, width, 1],
                 "data": kpb2.pack("f16", [0.0] * (width * height))},
                {"name": "precision", "dtype": "f32", "shape": [1, height, width, 1], "data": precision},
            ]

        first = stream_c(0, "continuous", threshold=4.0)
        body = b"".join([
            self.frame(0, "continuous", first, tensors(1.0)),
            self.frame(1, "continuous", {"clock": {"time_flicks": 29_400_000}}, tensors(3.0)),
            self.frame(2, "cut", {"clock": {"time_flicks": 58_800_000, "continuity": "cut", "shot_id": "s2"}},
                       tensors(5.0)),
            self.frame(3, "continuous", {"clock": {"time_flicks": 88_200_000, "continuity": "continuous"}},
                       tensors(1.0)),
        ])
        stream = f"/v2/sessions/{opened['session_id']}/stream"
        status, answered = self.ask("POST", stream, body)
        self.assertEqual(status, 200, answered)
        frames = kpb2.split(answered, "response")
        self.assertEqual([frame.seq_id for frame in frames], [0, 1, 2, 3])
        states = [frame.manifest["extra"]["reference"] for frame in frames]
        self.assertEqual([state["flushed"] for state in states], [False, False, True, False])
        self.assertEqual([state["short_term_frames"] for state in states], [1, 2, 1, 2])
        # The long-term bank is not emptied by the cut.
        self.assertEqual([state["long_term_entries"] for state in states], [1, 1, 1, 1])
        unobserved = [frame.values("hdr_linear_rgb")[12] for frame in frames]
        # 1, then (3 + 1) / 2, then 5 alone after the cut, then (1 + 5) / 2.
        self.assertEqual(unobserved, [1.0, 2.0, 5.0, 3.0])
        for frame in frames:
            made = bytes(frame.data("hdr_linear_rgb"))
            self.assertEqual(made[:4 * 6], footage_bytes[:4 * 6])
            self.assertEqual(frame.manifest["observed_consistency_rms"], 0.0)
            self.assertEqual(frame.values("confidence")[:4], [1.0] * 4)

        # A frame without what the model needs is answered with why, and the others still are.
        status, answered = self.ask("POST", stream, self.frame(4, "continuous", {}, tensors(1.0)[1:]))
        self.assertEqual(status, 200)
        (refused,) = kpb2.split(answered, "response")
        self.assertIn("direct_radiance", refused.manifest["error"])
        self.assertEqual(refused.entries, [])
        # More frames than the session's chunk is refused whole.
        status, said = self.ask("POST", stream, body + body[: len(body) // 4])
        self.assertEqual(status, 400)
        status, said = self.ask("DELETE", f"/v2/sessions/{opened['session_id']}")
        self.assertEqual((status, said), (200, {"closed": opened["session_id"], "frames": 4}))
        self.assertEqual(self.ask("POST", stream, body)[0], 404)

    def test_an_observed_infinity_or_nan_is_kept_and_its_frame_says_numbers_json_can(self):
        width, height = 4, 2
        footage = [float("inf"), float("nan"), -float("inf")] + [0.5] * (width * height * 3 - 3)
        footage_bytes = kpb2.pack("f16", footage)
        status, opened = self.ask(
            "POST", "/v2/sessions", {"model": "kerf-reference", "size": [width, height], "chunk_frames": 1}
        )
        self.assertEqual(status, 201, opened)
        tensors = [
            {"name": "direct_radiance", "dtype": "f16", "shape": [1, height, width, 3],
             "data": kpb2.pack("f16", [1.0] * (width * height * 3))},
            {"name": "footage_rgb", "dtype": "f16", "shape": [1, height, width, 3], "data": footage_bytes},
            {"name": "precision", "dtype": "f32", "shape": [1, height, width, 1],
             "data": kpb2.pack("f32", [9.0] * (width * height))},
        ]
        status, answered = self.ask(
            "POST", f"/v2/sessions/{opened['session_id']}/stream",
            self.frame(0, "continuous", stream_c(0, "continuous", threshold=4.0), tensors),
        )
        self.assertEqual(status, 200, answered)
        # Read as Kerf reads it: a manifest with NaN in it would be refused here.
        (frame,) = kpb2.split(answered, "response")
        self.assertEqual(frame.manifest["observed_consistency_rms"], 0.0)
        self.assertEqual(bytes(frame.data("hdr_linear_rgb")), footage_bytes)

    def test_a_refused_request_ends_its_connection(self):
        import socket

        for request in (
            # No version said, with a body the server does not read whole.
            b"POST /v2/sessions HTTP/1.1\r\nHost: x\r\nAuthorization: Bearer " + self.key.encode()
            + b"\r\nContent-Length: 5\r\n\r\nhello",
            # No such path.
            b"GET /v2/nothing HTTP/1.1\r\nHost: x\r\nAuthorization: Bearer " + self.key.encode()
            + b"\r\nX-Kerf-Posterior-Version: 2\r\n\r\n",
        ):
            with socket.create_connection(("127.0.0.1", self.port), timeout=5) as connection:
                connection.sendall(request)
                answered = b""
                while True:
                    block = connection.recv(65536)
                    if not block:
                        break
                    answered += block
            self.assertTrue(answered.startswith((b"HTTP/1.1 400", b"HTTP/1.1 404")), answered)

    def test_a_file_is_answered_with_a_file_of_what_the_model_made(self):
        written = bytes.fromhex(CONTRACT_V2["kpb2_file"])
        status, made = self.ask("POST", "/v2/posterior?model=kerf-reference", written)
        self.assertEqual(status, 200, made)
        file = kpb2.parse(made, "file")
        file.verify_hashes()
        sent = kpb2.parse(written, "file")
        self.assertEqual(file.entry("hdr_linear_rgb")["shape"], [2, 2, 4, 3])
        self.assertEqual(file.manifest["stream_c"], sent.manifest["stream_c"])
        # No footage: frame 0 is what the engine drew, and frame 1, the same, blended with it.
        direct = sent.values("direct_radiance")
        out = file.values("hdr_linear_rgb")
        self.assertEqual(out[:24], direct[:24])
        self.assertEqual(out[24:], direct[24:])
        changed = bytearray(written)
        changed[sent.data_offset + 1] ^= 1
        status, said = self.ask("POST", "/v2/posterior", bytes(changed))
        self.assertEqual(status, 400)

    def test_a_dataset_reads_frames_of_files_in_place(self):
        folder = tempfile.mkdtemp()
        path = os.path.join(folder, "shot.kpb2")
        with open(path, "wb") as file:
            file.write(bytes.fromhex(CONTRACT_V2["kpb2_file"]))
        # Of a held-out file, its target frames are what is learnt from, unless every frame is asked for.
        targets = kpb2.Kpb2Dataset([path, path])
        self.assertEqual([targets[i]["stream_c"]["clock"]["time_flicks"] for i in range(len(targets))],
                         [29_400_000, 29_400_000])
        targets.close()
        dataset = kpb2.Kpb2Dataset([path, path], targets_only=False)
        self.assertEqual(len(dataset), 4)
        frame = dataset[3]
        self.assertEqual(frame["stream_c"]["clock"]["time_flicks"], 29_400_000)
        depth = CONTRACT_V2["kpb2_file_values"]["depth"]
        if kpb2.numpy is not None:
            self.assertEqual(frame["depth"].shape, (2, 4, 1))
            self.assertEqual(frame["depth"].ravel().tolist(), depth[8:])
            self.assertFalse(frame["depth"].flags.owndata)
        else:
            self.assertEqual(kpb2.unpack("f32", frame["depth"]), depth[8:])
        del frame
        dataset.close()


if __name__ == "__main__":
    unittest.main()

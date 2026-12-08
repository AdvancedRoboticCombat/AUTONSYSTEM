import importlib.util
import itertools
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest import mock

SCRIPTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPTS))
import test_exports as exports


class TestExportQueue(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.bin = self.root / "bin"
        self.bin.mkdir()
        env = mock.patch.dict(os.environ, {
            "XDG_CONFIG_HOME": str(self.root / "config"),
            "XDG_STATE_HOME": str(self.root / "state"),
            "PATH": str(self.bin) + os.pathsep + os.environ["PATH"],
            "FAKE_DRIVE": str(self.root / "drive"),
            "NEMESIS_SKIP_TEST_EXPORTS": "",
            "NEMESIS_TEST_EXPORT_RUN": "",
        })
        env.start()
        self.addCleanup(env.stop)
        self.config = self.root / "config/nemesis/test-exports.json"
        self.config.parent.mkdir(parents=True)
        self.config.write_text(json.dumps({"remote": "lab:"}))
        self.run_dir = self.root / "test run"
        self.run_dir.mkdir()
        self.frames = self.run_dir / "frames.csv"
        self.frames.write_text("frame,t\n0,1.0\n")

    def executable(self, name, body):
        p = self.bin / name
        p.write_text("#!" + sys.executable + "\n" + body)
        p.chmod(0o700)

    def queue(self):
        with exports._database() as db:
            return db.execute("SELECT * FROM files ORDER BY destination").fetchall()

    def test_export_before_opt_in_is_kept_local(self):
        self.config.unlink()
        exports.queue_files("camera", self.run_dir, [self.frames])
        self.assertTrue(self.frames.is_file())
        self.assertEqual(self.queue(), [])

    def test_unavailable_artifact_does_not_drop_other_files(self):
        missing = self.run_dir / "missing.csv"
        with self.assertLogs(exports.log, level="WARNING"):
            exports.queue_files("camera", self.run_dir, [missing, self.frames])
        row, = self.queue()
        self.assertEqual(Path(row["source"]), self.frames.resolve())

    def test_failed_imu_sync_reports_only_the_closed_raw_csv(self):
        dashboard = SCRIPTS.parent / "nemesis_dashboard"
        with mock.patch.object(sys, "path", [str(dashboard), *sys.path]):
            from backend import imu_recorder

        with (mock.patch.object(imu_recorder.ImuRecorder, "_run"),
              mock.patch.object(imu_recorder, "sync_frames_and_imu", side_effect=OSError("sync failed"))):
            recorder = imu_recorder.ImuRecorder(self.run_dir)
            with self.assertRaisesRegex(OSError, "sync failed"):
                recorder.close()

        self.assertEqual(recorder.saved_files, [self.run_dir / "imu.csv"])
        self.assertEqual(recorder.csv_path.read_text(), imu_recorder.IMU_CSV_HEADER)

    def test_upload_retries_in_a_new_process_without_duplicates(self):
        self.executable("rclone", """
import os
from pathlib import Path
import shutil
import sys
assert sys.argv[1:5] == ["copyto", "--checksum", "--retries", "1"]
drive = Path(os.environ["FAKE_DRIVE"])
if not drive.exists():
    sys.exit("offline")
source = Path(sys.argv[5])
remote, path = sys.argv[6].split(":", 1)
assert remote == "lab"
target = drive / path
target.parent.mkdir(parents=True, exist_ok=True)
if not target.exists() or target.read_bytes() != source.read_bytes():
    shutil.copyfile(source, target)
""")
        exports.queue_files("camera", self.run_dir, [self.frames])
        self.assertEqual(self.queue()[0]["state"], "pending")
        subprocess.run([sys.executable, str(SCRIPTS / "test_exports.py"), "upload"], check=True)
        self.assertEqual(self.queue()[0]["state"], "failed")
        self.assertTrue(self.frames.is_file())

        drive = Path(os.environ["FAKE_DRIVE"])
        drive.mkdir()
        subprocess.run([sys.executable, str(SCRIPTS / "test_exports.py"), "retry"], check=True)
        row, = self.queue()
        self.assertEqual(row["state"], "uploaded")
        target = drive / row["destination"]
        self.assertEqual(target.read_bytes(), self.frames.read_bytes())

        exports.queue_files("camera", self.run_dir, [self.frames])
        self.assertEqual(self.queue()[0]["state"], "uploaded")
        self.assertEqual([p for p in drive.rglob("*") if p.is_file()], [target])

    def test_unfinished_replacement_stays_local_until_registered(self):
        exports.queue_files("camera", self.run_dir, [self.frames])
        self.frames.write_text("incomplete")
        with mock.patch.object(exports.subprocess, "run") as command:
            exports.upload()
            command.assert_not_called()
        self.assertEqual(self.queue()[0]["state"], "failed")
        self.frames.write_text("frame,t\n1,2.0\n")
        exports.queue_files("camera", self.run_dir, [self.frames])
        self.assertEqual(self.queue()[0]["state"], "pending")

    def test_sim2real_releases_capture_analysis_and_logs_together(self):
        report = self.run_dir / "report.md"
        report.write_text("measurements")
        logs = self.run_dir / "logs"
        logs.mkdir()
        (logs / "recorder.log").write_text("closed")
        with mock.patch.dict(os.environ, {"NEMESIS_TEST_EXPORT_RUN": str(self.run_dir)}):
            exports.queue_files("camera", self.run_dir, [self.frames])
            exports.queue_files("sim2real", self.run_dir, [report])
        self.assertEqual({row["state"] for row in self.queue()}, {"held"})
        with mock.patch.object(exports, "_upload_one") as transfer:
            exports.upload()
            transfer.assert_not_called()
        exports.release_run(self.run_dir)
        rows = self.queue()
        self.assertEqual(len(rows), 3)
        self.assertEqual({row["state"] for row in rows}, {"pending"})
        self.assertEqual({row["destination"].split("/")[1] for row in rows}, {
            rows[0]["destination"].split("/")[1]
        })
        self.assertTrue(all(row["destination"].startswith("sim2real/") for row in rows))

    def test_zorro_import_copies_and_reuses_the_same_session(self):
        radio = self.root / "radio.csv"
        radio.write_text("radio data")
        exports.queue_files("camera", self.run_dir, [self.frames])
        exports.import_zorro(self.run_dir, [radio], "camera")
        exports.import_zorro(self.run_dir, [radio], "camera")
        frames, copied = self.queue()
        self.assertEqual(copied["destination"], frames["destination"].replace("frames.csv", "zorro_logs/radio.csv"))
        self.assertEqual((self.run_dir / "zorro_logs/radio.csv").read_bytes(), radio.read_bytes())
        radio.write_text("different radio data")
        with self.assertRaisesRegex(ValueError, "different file"):
            exports.import_zorro(self.run_dir, [radio], "camera")

    @unittest.skipUnless(shutil.which("ffmpeg") and importlib.util.find_spec("cv2"),
                         "needs FFmpeg and OpenCV")
    def test_camera_only_reconnect_finalizes_each_segment(self):
        import numpy as np

        dashboard = SCRIPTS.parent / "nemesis_dashboard"
        spec = importlib.util.spec_from_file_location("test_record_camera", dashboard / "record_camera.py")
        camera = importlib.util.module_from_spec(spec)
        settings = {"Width": 32, "Height": 32, "AcquisitionFrameRate": 30}
        setup = SimpleNamespace(
            configure_camera=lambda *_args, **_kwargs: (settings, {}),
            SETTINGS_FILE=self.root / "settings.json",
            pipeline=lambda _settings: "fake-camera",
        )
        with (mock.patch.object(sys, "path", [str(dashboard), *sys.path]),
              mock.patch.dict(sys.modules, {"camera_setup": setup}),
              mock.patch.object(os, "chdir")):
            spec.loader.exec_module(camera)

        signals = {}
        captured_segments = []
        wall_clock = itertools.count(step=4)
        image = np.zeros((32, 32, 3), dtype=np.uint8)

        def connect(*_):
            segment = len(captured_segments)
            self.assertEqual(len(self.queue()), 2 * segment)

            def read():
                if segment:
                    signals[signal.SIGINT](signal.SIGINT, None)
                    return True, image
                return next(frames)

            frames = iter([(True, image), (False, None)])
            captured_segments.append(segment)
            return SimpleNamespace(isOpened=lambda: True, read=read, release=lambda: None)

        args = SimpleNamespace(out=str(self.run_dir / "camera"), scale=1.0, no_imu=True, no_display=True)
        clock = SimpleNamespace(time=time.time, monotonic=time.monotonic,
                                perf_counter=lambda: next(wall_clock), sleep=lambda _seconds: None)
        with (mock.patch.object(camera, "parse_args", return_value=args),
              mock.patch.object(camera, "find_camera_ip", return_value="127.0.0.1"),
              mock.patch.object(camera, "load_camera_config", return_value=settings),
              mock.patch.object(camera, "time", clock),
              mock.patch.object(camera.signal, "signal", side_effect=signals.__setitem__),
              mock.patch.object(camera.cv2, "VideoCapture", side_effect=connect)):
            camera.main()

        rows = self.queue()
        self.assertEqual(len(rows), 4)
        self.assertEqual(len({Path(row["source"]).parent for row in rows}), 2)
        self.assertEqual({Path(row["source"]).name for row in rows}, {"video.mp4", "frames.csv"})
        self.assertTrue(all(Path(row["source"]).stat().st_size for row in rows))

    def test_ros_recording_is_queued_after_interrupt_and_index_close(self):
        self.executable("ros2", """
from pathlib import Path
import signal
import sys
folder = Path(sys.argv[sys.argv.index("-o") + 1])
folder.mkdir()
def close(sig, frame):
    (folder / "metadata.yaml").write_text("final metadata")
    sys.exit(0)
signal.signal(signal.SIGINT, close)
(folder / "bag_0.mcap").write_bytes(b"bag")
while True:
    signal.pause()
""")
        folder = self.root / "bag"
        child = subprocess.Popen(
            [sys.executable, str(SCRIPTS / "test_exports.py"), "record-bag", str(folder)],
            stdin=subprocess.DEVNULL,
        )
        try:
            deadline = time.monotonic() + 5
            while not (folder / "bag_0.mcap").exists() and time.monotonic() < deadline:
                time.sleep(0.01)
            self.assertTrue((folder / "bag_0.mcap").exists())
            self.assertEqual(self.queue(), [])
        finally:
            child.send_signal(signal.SIGINT)
            child.wait(timeout=5)
        self.assertEqual({Path(row["source"]).name for row in self.queue()}, {"metadata.yaml", "bag_0.mcap"})

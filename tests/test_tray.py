import io
import json
import sys
import time
import unittest
from types import SimpleNamespace
from unittest.mock import patch


@unittest.skipUnless(sys.platform == "win32", "Lanceur Windows")
class TrayTests(unittest.TestCase):
    def test_ready_child_prevents_startup_timeout(self):
        import tray

        controller = tray.ServerController(lambda: None)
        controller._proc = SimpleNamespace(pid=10, poll=lambda: None)
        controller._state = tray.STARTING
        controller._started_at = time.monotonic() - tray.START_TIMEOUT - 1
        payload = {"status": "ok", "pid": 20, "active_jobs": 1}
        with (patch.object(tray.urllib.request, "urlopen",
                           side_effect=lambda *args, **kwargs: io.BytesIO(json.dumps(payload).encode())),
              patch.object(tray.psutil, "Process", return_value=SimpleNamespace(ppid=lambda: 10)),
              patch.object(controller, "stop") as stop):
            self.assertIn("Serveur pret", controller.poll())
            self.assertEqual(controller.state, tray.RUNNING)
            self.assertEqual(controller.active_jobs(), 1)
            stop.assert_not_called()

    def test_health_only_accepts_the_launched_process_or_its_child(self):
        import tray

        controller = tray.ServerController(lambda: None)
        controller._proc = SimpleNamespace(pid=10)
        for pid, parent, healthy in ((10, None, True), (30, 40, False), ("10", None, False)):
            with (self.subTest(pid=pid),
                  patch.object(tray.urllib.request, "urlopen", return_value=io.BytesIO(
                      json.dumps({"status": "ok", "pid": pid}).encode()
                  )), patch.object(tray.psutil, "Process", return_value=SimpleNamespace(ppid=lambda: parent))):
                self.assertEqual(controller.health() is not None, healthy)

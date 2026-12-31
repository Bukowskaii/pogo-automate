"""AdbClient transport resolution / reconnect, against a fake adb.

    .venv\\Scripts\\python.exe -m unittest discover -s tests -v
"""

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src import adb_client
from src.adb_client import AdbClient, AdbConnectionError, AdbError, AdbTimeoutError, ScreenSize


class FakeAdbExe:
    """Simulates the adb CLI: a set of transports, each mapped to the
    phone (hardware serial) behind it, plus addresses `adb connect` can
    reach and mDNS adverts."""

    def __init__(self, transports=None, reachable=None, mdns=None):
        self.transports = dict(transports or {})   # adb serial -> (hw serial, state)
        self.reachable = dict(reachable or {})     # ip:port -> hw serial
        self.mdns = list(mdns or [])                # (instance, service, addr)
        self.calls = []
        self.fail_next_targeted = 0                 # simulate a dropped link

    def __call__(self, cmd, capture_output, timeout):
        args = cmd[1:]
        target = None
        if args[:1] == ["-s"]:
            target, args = args[1], args[2:]
        self.calls.append((target, args))

        def ok(out=""):
            return subprocess.CompletedProcess(cmd, 0, out.encode(), b"")

        def err(msg):
            return subprocess.CompletedProcess(cmd, 1, b"", msg.encode())

        if target is None:
            if args == ["devices"]:
                rows = "".join(f"{t}\t{st}\n" for t, (_, st) in self.transports.items())
                return ok("List of devices attached\n" + rows)
            if args[:2] == ["mdns", "services"]:
                return ok("List of discovered mdns services\n"
                          + "".join(f"{i}\t{s}\t{a}\n" for i, s, a in self.mdns))
            if args[0] == "connect":
                addr = args[1]
                if addr in self.reachable:
                    self.transports[addr] = (self.reachable[addr], "device")
                    return ok(f"connected to {addr}\n")
                return ok(f"failed to connect to '{addr}': No route to host\n")
            if args[0] == "disconnect":
                self.transports.pop(args[1], None)
                return ok()
        if target not in self.transports:
            # Exact wording from Windows platform-tools 37 (no "error:").
            return err(f"adb.exe: device '{target}' not found")
        if self.transports[target][1] != "device":
            return err("adb.exe: error: device offline")
        if self.fail_next_targeted:
            self.fail_next_targeted -= 1
            return err("error: closed")
        if args == ["shell", "getprop ro.serialno"]:
            return ok(self.transports[target][0] + "\n")
        if args == ["shell", "wm size"]:
            return ok("Physical size: 1080x2400\n")
        return ok(f"ran {args} on {target}")


class ClientTestBase(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.store = Path(tmp.name) / "wireless_devices.json"
        patches = [
            mock.patch.object(adb_client, "WIRELESS_DEVICES_FILE", self.store),
            mock.patch.object(adb_client, "RECONNECT_WINDOW_S", 0),
            mock.patch.object(adb_client.time, "sleep", lambda s: None),
        ]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)

    def client(self, fake, serial):
        p = mock.patch.object(adb_client.subprocess, "run", fake)
        p.start()
        self.addCleanup(p.stop)
        return AdbClient(serial=serial, log=lambda m: None)


class ResolveTests(ClientTestBase):
    def test_usb_transport_used_directly(self):
        fake = FakeAdbExe({"PHONE1": ("PHONE1", "device")})
        adb = self.client(fake, "PHONE1")
        self.assertEqual(adb.require_device(), "PHONE1")
        self.assertEqual(adb.transport, "PHONE1")

    def test_usb_preferred_over_wifi_for_same_phone(self):
        fake = FakeAdbExe({"10.0.0.5:5555": ("PHONE1", "device"), "PHONE1": ("PHONE1", "device")})
        adb = self.client(fake, "PHONE1")
        adb.require_device()
        self.assertEqual(adb.transport, "PHONE1")

    def test_hardware_serial_finds_existing_wifi_transport(self):
        fake = FakeAdbExe({"10.0.0.9:5555": ("OTHER", "device"), "10.0.0.5:5555": ("PHONE1", "device")})
        adb = self.client(fake, "PHONE1")
        self.assertEqual(adb.require_device(), "PHONE1")
        self.assertEqual(adb.transport, "10.0.0.5:5555")
        adb.tap(1, 2)
        self.assertEqual(fake.calls[-1], ("10.0.0.5:5555", ["shell", "input tap 1 2"]))
        self.assertEqual(adb_client.load_wireless_devices(self.store), {"PHONE1": "10.0.0.5:5555"})

    def test_connects_to_remembered_address(self):
        adb_client.remember_wireless_address("PHONE1", "10.0.0.5:5555", self.store)
        fake = FakeAdbExe({}, reachable={"10.0.0.5:5555": "PHONE1"})
        adb = self.client(fake, "PHONE1")
        adb.require_device()
        self.assertEqual(adb.transport, "10.0.0.5:5555")

    def test_connects_via_mdns_advert(self):
        fake = FakeAdbExe({}, reachable={"10.0.0.5:41234": "PHONE1"},
                          mdns=[("adb-PHONE1-AbC12x", "_adb-tls-connect._tcp", "10.0.0.5:41234")])
        adb = self.client(fake, "PHONE1")
        adb.require_device()
        self.assertEqual(adb.transport, "10.0.0.5:41234")

    def test_address_serial_is_replaced_by_hardware_serial(self):
        fake = FakeAdbExe({"10.0.0.5:5555": ("PHONE1", "device")})
        adb = self.client(fake, "10.0.0.5:5555")
        self.assertEqual(adb.require_device(), "PHONE1")

    def test_unreachable_raises_with_setup_hint(self):
        fake = FakeAdbExe({})
        adb = self.client(fake, "PHONE1")
        with self.assertRaisesRegex(AdbError, "wireless_setup"):
            adb.require_device()

    def test_wrong_phone_at_remembered_address_is_rejected(self):
        adb_client.remember_wireless_address("PHONE1", "10.0.0.5:5555", self.store)
        fake = FakeAdbExe({}, reachable={"10.0.0.5:5555": "SOMEONE_ELSE"})
        adb = self.client(fake, "PHONE1")
        with self.assertRaises(AdbError):
            adb.require_device()


class ConnectionErrorPatternTests(unittest.TestCase):
    def test_classifies_adb_messages(self):
        dropped = [
            "adb.exe: device '192.168.1.23:5555' not found",
            "adb: error: device 'R58N00000AA' not found",
            "error: device offline",
            "adb.exe: error: closed",
            "error: no devices/emulators found",
        ]
        not_dropped = [
            "/system/bin/sh: gzip: not found",
            "closed",
            "Error: unknown command",
        ]
        for msg in dropped:
            self.assertTrue(adb_client._CONNECTION_ERROR_RE.search(msg), msg)
        for msg in not_dropped:
            self.assertFalse(adb_client._CONNECTION_ERROR_RE.search(msg), msg)


class ReconnectTests(ClientTestBase):
    def test_usb_drop_falls_over_to_wifi_and_retries_command(self):
        adb_client.remember_wireless_address("PHONE1", "10.0.0.5:5555", self.store)
        fake = FakeAdbExe({"PHONE1": ("PHONE1", "device")}, reachable={"10.0.0.5:5555": "PHONE1"})
        adb = self.client(fake, "PHONE1")
        adb.require_device()
        del fake.transports["PHONE1"]  # cable pulled
        adb.tap(5, 6)
        self.assertEqual(adb.transport, "10.0.0.5:5555")
        self.assertEqual(fake.calls[-1], ("10.0.0.5:5555", ["shell", "input tap 5 6"]))
        self.assertEqual(adb.serial, "PHONE1")

    def test_offline_wifi_transport_is_dropped_and_reconnected(self):
        fake = FakeAdbExe({"10.0.0.5:5555": ("PHONE1", "device")}, reachable={"10.0.0.5:5555": "PHONE1"})
        adb = self.client(fake, "PHONE1")
        adb.require_device()
        fake.transports["10.0.0.5:5555"] = ("PHONE1", "offline")
        adb.tap(1, 1)
        self.assertIn((None, ["disconnect", "10.0.0.5:5555"]), fake.calls)
        self.assertEqual(fake.calls[-1], ("10.0.0.5:5555", ["shell", "input tap 1 1"]))

    def test_gone_for_good_raises_connection_error(self):
        fake = FakeAdbExe({"PHONE1": ("PHONE1", "device")})
        adb = self.client(fake, "PHONE1")
        adb.require_device()
        del fake.transports["PHONE1"]
        with self.assertRaises(AdbConnectionError):
            adb.tap(1, 1)

    def test_an_input_that_must_not_go_out_late_is_not_sent_again(self):
        adb = AdbClient(serial="X", log=lambda m: None)
        adb.resend = False
        with mock.patch.object(adb, "_adb", side_effect=AdbConnectionError("device offline")) as sent, \
                mock.patch.object(adb, "_wait_for_reconnect") as reconnect, self.assertRaises(AdbConnectionError):
            adb._run(["shell", "input tap 1 1"])
        self.assertEqual(sent.call_count, 1)
        reconnect.assert_not_called()

    def test_command_failure_on_live_device_is_not_treated_as_disconnect(self):
        fake = FakeAdbExe({"PHONE1": ("PHONE1", "device")})
        adb = self.client(fake, "PHONE1")
        adb.require_device()
        with mock.patch.object(adb, "_wait_for_reconnect") as reconnect:
            orig = fake.__call__

            def failing(cmd, capture_output, timeout):
                if "gzip" in " ".join(cmd):
                    return subprocess.CompletedProcess(cmd, 127, b"", b"/system/bin/sh: gzip: not found")
                return orig(cmd, capture_output, timeout)

            with mock.patch.object(adb_client.subprocess, "run", failing):
                with self.assertRaises(AdbError) as ctx:
                    adb._run(["exec-out", "screencap | gzip -1"], binary=True)
            self.assertNotIsInstance(ctx.exception, AdbConnectionError)
            reconnect.assert_not_called()


class CaptureModeTests(unittest.TestCase):
    """screencap_bgr must only walk down the gzip -> raw -> png ladder
    for failures that say something about the MODE."""

    def setUp(self):
        p = mock.patch.object(adb_client.time, "sleep", lambda s: None)
        p.start()
        self.addCleanup(p.stop)
        self.adb = AdbClient(serial="PHONE1", log=lambda m: None)
        self.adb.transport = "10.0.0.5:5555"
        self.adb._to_base = lambda frame: frame  # frames here are only names
        self.calls = []

    def script(self, outcomes):
        """outcomes: list of (mode_expected, result) consumed in order;
        result is an Exception to raise or a value to return."""
        outcomes = list(outcomes)

        def capture_via(mode):
            self.calls.append(mode)
            expected, result = outcomes.pop(0)
            self.assertEqual(mode, expected)
            if isinstance(result, Exception):
                raise result
            return result
        self.adb._capture_via = capture_via

    def test_timeout_retries_same_mode_instead_of_demoting(self):
        self.script([("gzip", AdbTimeoutError("slow")), ("gzip", "frame")])
        self.assertEqual(self.adb.screencap_bgr(), "frame")
        self.assertEqual(self.adb._capture_mode, "gzip")
        self.assertEqual(self.calls, ["gzip", "gzip"])

    def test_proven_mode_survives_a_bad_frame(self):
        self.script([("gzip", "f1"), ("gzip", AdbError("truncated")), ("gzip", "f2")])
        self.adb.screencap_bgr()
        self.assertEqual(self.adb.screencap_bgr(), "f2")
        self.assertEqual(self.adb._capture_mode, "gzip")

    def test_unsupported_mode_falls_through_the_ladder(self):
        self.script([("gzip", AdbError("sh: gzip: not found")), ("raw", "frame")])
        self.assertEqual(self.adb.screencap_bgr(), "frame")
        self.assertEqual(self.adb._capture_mode, "raw")

    def test_wifi_gets_longer_capture_timeout(self):
        self.assertEqual(self.adb._capture_timeout(), AdbClient._CAPTURE_TIMEOUT_NETWORK)
        self.adb.transport = "PHONE1"
        self.assertEqual(self.adb._capture_timeout(), AdbClient._CAPTURE_TIMEOUT_USB)

    def test_gives_up_with_details_after_retries(self):
        self.script([("gzip", AdbTimeoutError("slow"))] * 3)
        with self.assertRaisesRegex(AdbError, "after 3 attempts"):
            self.adb.screencap_bgr()


class ScreenSizeTests(unittest.TestCase):
    """Every phone is presented as 1080 wide."""

    def phone(self, width, height):
        adb = AdbClient(serial="PHONE1", log=lambda m: None)
        self.sent = []

        def shell(command, timeout=15):
            self.sent.append(command)
            return f"Physical size: 1080x2400\nOverride size: {width}x{height}\n"
        adb.shell = shell
        adb._capture_round = lambda attempts: (np.zeros((height, width, 3), np.uint8), False)
        return adb

    def test_captures_and_taps_are_scaled(self):
        for width, height, logical, tap in ((720, 1600, 2400, "input tap 360 800"),
                                            (1080, 1920, 1920, "input tap 540 1200"),
                                            (1440, 3200, 2400, "input tap 720 1600")):
            with self.subTest(width=width):
                adb = self.phone(width, height)
                self.assertEqual(adb.screen_size(), ScreenSize(1080, logical))
                self.assertEqual(adb.screencap_bgr().shape, (logical, 1080, 3))
                adb.tap(540, 1200)
                self.assertEqual(self.sent[-1], tap)

    def test_swipe_scales_places_but_not_time(self):
        adb = self.phone(1440, 3200)
        adb.swipe(540, 1500, 540, 750, 300)
        self.assertEqual(self.sent[-1], "input swipe 720 2000 720 1000 300")

    def test_a_size_change_is_noticed_from_the_captures(self):
        adb = self.phone(1080, 2400)
        adb.screencap_bgr()
        adb._capture_round = lambda attempts: (np.zeros((3200, 1440, 3), np.uint8), False)
        adb.screencap_bgr()
        self.assertEqual(adb.physical_size(), ScreenSize(1440, 3200))

    def test_a_sideways_frame_does_not_change_the_size(self):
        adb = self.phone(1080, 2400)
        adb.screen_size()
        adb._capture_round = lambda attempts: (np.zeros((1080, 2400, 3), np.uint8), False)
        self.assertEqual(adb.screencap_bgr().shape, (1080, 2400, 3))
        self.assertEqual(adb.physical_size(), ScreenSize(1080, 2400))


if __name__ == "__main__":
    unittest.main()
